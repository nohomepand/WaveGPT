import io
import json
import pickle
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from diskcache_rs import Cache
from numba import njit

from .base import _Tokenizer

_FIT_CHUNK_SIZE = 1_000_000
_FIT_TEXT_CHUNK_SIZE = 262_144
_FIT_SEPARATOR = np.iinfo(np.int32).min


@njit(cache=True)
def _apply_bpe_jit(sequence: np.ndarray, left: np.ndarray, right: np.ndarray, new_value: np.ndarray) -> tuple[np.ndarray, int]:
    current = sequence.copy()
    current_size = current.size
    for merge_index in range(left.size):
        merged_sequence = np.empty(current_size, dtype=np.int64)
        output_size = 0
        i = 0
        while i < current_size:
            if i + 1 < current_size and current[i] == left[merge_index] and current[i + 1] == right[merge_index]:
                merged_sequence[output_size] = new_value[merge_index]
                output_size += 1
                i += 2
            else:
                merged_sequence[output_size] = current[i]
                output_size += 1
                i += 1
        current = merged_sequence[:output_size]
        current_size = output_size
    return current, current_size

@njit(cache=True)
def _lookup_internal_jit(tokens: np.ndarray, codepoints: np.ndarray, codepoint_ids: np.ndarray,
                          synthetic: np.ndarray, synthetic_ids: np.ndarray, unk_id: int) -> np.ndarray:
    result = np.empty(tokens.size, dtype=np.int64)
    for i in range(tokens.size):
        found = False
        if tokens[i] >= 0:
            for j in range(codepoints.size):
                if tokens[i] == codepoints[j]:
                    result[i] = codepoint_ids[j]
                    found = True
                    break
        else:
            for j in range(synthetic.size):
                if tokens[i] == synthetic[j]:
                    result[i] = synthetic_ids[j]
                    found = True
                    break
        if not found:
            result[i] = unk_id
    return result

@njit(cache=True)
def _expand_internal_jit(tokens: np.ndarray, left: np.ndarray, right: np.ndarray, new_value: np.ndarray) -> tuple[np.ndarray, int]:
    max_output = tokens.size * (new_value.size + 2)
    if max_output < 1:
        max_output = 1
    output = np.empty(max_output, dtype=np.int64)
    output_size = 0
    stack_capacity = (new_value.size + 2) * 2
    if stack_capacity < 2:
        stack_capacity = 2
    stack = np.empty(stack_capacity, dtype=np.int64)

    for token_index in range(tokens.size):
        stack_size = 1
        stack[0] = tokens[token_index]
        while stack_size > 0:
            stack_size -= 1
            token = stack[stack_size]
            if token >= 0:
                if output_size < max_output:
                    output[output_size] = token
                    output_size += 1
            else:
                merge_index = -1
                for i in range(new_value.size):
                    if token == new_value[i]:
                        merge_index = i
                        break
                if merge_index >= 0:
                    if stack_size + 2 <= stack_capacity:
                        stack[stack_size] = right[merge_index]
                        stack[stack_size + 1] = left[merge_index]
                        stack_size += 2
                elif output_size < max_output:
                    output[output_size] = token
                    output_size += 1
    return output, output_size


class JapaneseTokenizer(_Tokenizer):
    """A character/BPE tokenizer with Numba-JIT encode and merge cores."""

    def __init__(
        self,
        vocab_size: int = 8000,
        unk_token: str = "<unk>",
        cache_dir: str | Path = "./data/japanese_tokenizer_cache",
        disk_write_threshold: None | int = 32 * 1024 * 1024,
    ):
        if vocab_size < 4:
            raise ValueError("vocab_size must be at least 4")
        self._vocab_size_limit = vocab_size
        self.unk_token = unk_token
        self.special_tokens = ("<pad>", "<unk>", "<bos>", "<eos>")
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = range(4)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_temp_dir = tempfile.TemporaryDirectory(
            prefix="japanese-tokenizer-",
            dir=self.cache_dir,
        )
        self.cache = Cache(
            self._cache_temp_dir.name,
            disk_write_threshold=disk_write_threshold,
        )
        self._vocab_size = 0
        self._store_vocabulary(self.special_tokens)
        self.merges: list[tuple[str, str]] = []
        self._merge_left = np.empty(0, dtype=np.int64)
        self._merge_right = np.empty(0, dtype=np.int64)
        self._merge_new = np.empty(0, dtype=np.int64)
        self._merge_index: dict[int, int] = {}
        self._internal_text_cache: dict[int, str] = {}
        self._codepoints = np.empty(0, dtype=np.int64)
        self._codepoint_ids = np.empty(0, dtype=np.int64)
        self._synthetic = np.empty(0, dtype=np.int64)
        self._synthetic_ids = np.empty(0, dtype=np.int64)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @staticmethod
    def _token_key(token: str) -> str:
        return "token." + json.dumps(token, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _id_key(token_id: int) -> str:
        return f"id.{token_id}"

    def _token_id(self, token: str) -> int | None:
        value = self.cache.get(self._token_key(token))
        return int(value) if value is not None else None

    def _token_for_id(self, token_id: int) -> str | None:
        value = self.cache.get(self._id_key(token_id))
        return str(value) if value is not None else None

    def _store_vocabulary(self, tokens: Sequence[str]) -> None:
        self.cache.clear()
        self._vocab_size = len(tokens)
        for token_id, token in enumerate(tokens):
            self.cache.set(self._token_key(token), token_id)
            self.cache.set(self._id_key(token_id), token)

    def _vocabulary_by_token(self) -> dict[str, int]:
        return {
            token: token_id
            for token_id in range(self._vocab_size)
            if (token := self._token_for_id(token_id)) is not None
        }

    def _vocabulary_by_id(self) -> dict[int, str]:
        return {
            token_id: token
            for token_id in range(self._vocab_size)
            if (token := self._token_for_id(token_id)) is not None
        }

    @property
    def token_to_id(self) -> dict[str, int]:
        return self._vocabulary_by_token()

    @property
    def id_to_token(self) -> dict[int, str]:
        return self._vocabulary_by_id()

    def _ensure_character_vocabulary(self, text: str) -> None:
        """Register unseen characters for unfitted character-tokenizer fallback."""
        for char in text:
            if self._token_id(char) is not None or self._vocab_size >= self._vocab_size_limit:
                continue
            token_id = self._vocab_size
            self._vocab_size += 1
            self.cache.set(self._token_key(char), token_id)
            self.cache.set(self._id_key(token_id), char)
            self._codepoints = np.append(self._codepoints, ord(char))
            self._codepoint_ids = np.append(self._codepoint_ids, token_id)

    @staticmethod
    def _flat_offsets(corpus: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.zeros(len(corpus) + 1, dtype=np.int64)
        for i, sequence in enumerate(corpus):
            offsets[i + 1] = offsets[i] + sequence.size
        flat = np.concatenate(corpus) if corpus else np.empty(0, dtype=np.int64)
        return flat, offsets

    @staticmethod
    def _decode_pair_key(key: int) -> tuple[int, int]:
        left = key >> 32
        right = key & 0xFFFFFFFF
        if left >= 0x80000000:
            left -= 0x100000000
        if right >= 0x80000000:
            right -= 0x100000000
        return left, right

    @staticmethod
    def _count_corpus_pairs(
        corpus: np.memmap,
        corpus_size: int,
        connection: sqlite3.Connection,
    ) -> tuple[int, int, int] | None:
        connection.execute("DELETE FROM pair_counts")
        for start in range(0, corpus_size - 1, _FIT_CHUNK_SIZE):
            end = min(corpus_size - 1, start + _FIT_CHUNK_SIZE)
            left = np.asarray(corpus[start:end])
            right = np.asarray(corpus[start + 1:end + 1])
            valid = (left != _FIT_SEPARATOR) & (right != _FIT_SEPARATOR)
            if not np.any(valid):
                continue

            left_values = left[valid].view(np.uint32).astype(np.uint64)
            right_values = right[valid].view(np.uint32).astype(np.uint64)
            keys = (left_values << np.uint64(32)) | right_values
            unique_keys, counts = np.unique(keys, return_counts=True)

            def rows():
                for key, count in zip(unique_keys, counts):
                    pair = JapaneseTokenizer._decode_pair_key(int(key))
                    yield pair[0], pair[1], int(count)

            connection.executemany(
                """
                INSERT INTO pair_counts (left_token, right_token, frequency)
                VALUES (?, ?, ?)
                ON CONFLICT (left_token, right_token)
                DO UPDATE SET frequency = frequency + excluded.frequency
                """,
                rows(),
            )
        connection.commit()
        row = connection.execute(
            """
            SELECT left_token, right_token, frequency
            FROM pair_counts
            ORDER BY frequency DESC, left_token DESC, right_token DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), int(row[1]), int(row[2])

    @staticmethod
    def _merge_corpus_pair(
        corpus: np.memmap,
        output: np.memmap,
        corpus_size: int,
        pair: tuple[int, int],
        synthetic: int,
    ) -> int:
        output_size = 0
        skip_first = False
        for start in range(0, corpus_size, _FIT_CHUNK_SIZE):
            start_count = min(_FIT_CHUNK_SIZE, corpus_size - start)
            values = np.asarray(corpus[start:min(corpus_size, start + start_count + 1)])
            starts = values[:start_count]
            match_count = min(start_count, values.size - 1)
            matches = np.zeros(start_count, dtype=np.bool_)
            if match_count:
                matches[:match_count] = (
                    (starts[:match_count] == pair[0])
                    & (values[1:match_count + 1] == pair[1])
                )
            if skip_first:
                matches[0] = False

            positions = np.arange(start_count)
            match_starts = matches.copy()
            if start_count > 1:
                match_starts[1:] &= ~matches[:-1]
            latest_match_start = np.maximum.accumulate(
                np.where(match_starts, positions, 0)
            )
            chosen = matches & ((positions - latest_match_start) % 2 == 0)
            keep = np.ones(start_count, dtype=np.bool_)
            if skip_first:
                keep[0] = False
            if start_count > 1:
                keep[1:] &= ~chosen[:-1]

            merged = starts[keep].copy()
            merge_positions = np.flatnonzero(chosen)
            if merge_positions.size:
                output_positions = np.cumsum(keep, dtype=np.int64)[merge_positions] - 1
                merged[output_positions] = synthetic
            output[output_size:output_size + merged.size] = merged
            output_size += merged.size
            skip_first = bool(
                start + start_count < corpus_size and chosen[-1]
            )
        return output_size

    def _fit_disk_corpus(
        self,
        texts: Iterable[str] | str,
        num_merges: int,
        work_dir: str,
    ) -> tuple[list[int], list[int], list[int], set[int]]:
        corpus_path = Path(work_dir) / "corpus-0.bin"
        alternate_path = Path(work_dir) / "corpus-1.bin"
        corpus_size = 0
        with corpus_path.open("wb") as corpus_file:
            text_iterable = (texts,) if isinstance(texts, str) else texts
            for text in text_iterable:
                if not isinstance(text, str):
                    raise TypeError("JapaneseTokenizer.fit expects text strings")
                if not text:
                    continue
                for start in range(0, len(text), _FIT_TEXT_CHUNK_SIZE):
                    chunk = text[start:start + _FIT_TEXT_CHUNK_SIZE]
                    codepoints = np.fromiter(map(ord, chunk), dtype=np.int32, count=len(chunk))
                    codepoints.tofile(corpus_file)
                    corpus_size += codepoints.size
                np.asarray([_FIT_SEPARATOR], dtype=np.int32).tofile(corpus_file)
                corpus_size += 1

        if corpus_size == 0:
            raise ValueError("texts must contain at least one non-empty string")

        original_codepoints: set[int] = set()
        corpus = np.memmap(corpus_path, dtype=np.int32, mode="r", shape=(corpus_size,))
        for start in range(0, corpus_size, _FIT_CHUNK_SIZE):
            chunk = np.asarray(corpus[start:min(corpus_size, start + _FIT_CHUNK_SIZE)])
            original_codepoints.update(
                int(codepoint)
                for codepoint in np.unique(chunk)
                if codepoint >= 0
            )
            del chunk

        current_path = corpus_path
        left: list[int] = []
        right: list[int] = []
        new_value: list[int] = []
        max_merges = min(num_merges, self._vocab_size_limit - len(self.special_tokens))
        connection = sqlite3.connect(Path(work_dir) / "pair-counts.sqlite3")
        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA temp_store = FILE")
            connection.execute("PRAGMA cache_size = -32768")
            connection.execute(
                """
                CREATE TABLE pair_counts (
                    left_token INTEGER NOT NULL,
                    right_token INTEGER NOT NULL,
                    frequency INTEGER NOT NULL,
                    PRIMARY KEY (left_token, right_token)
                ) WITHOUT ROWID
                """
            )
            connection.execute(
                """
                CREATE INDEX pair_counts_by_frequency
                ON pair_counts (frequency DESC, left_token DESC, right_token DESC)
                """
            )

            for i in range(max_merges):
                print(f"Fitting BPE merge {i + 1}/{max_merges}...")
                best_pair = self._count_corpus_pairs(
                    corpus,
                    corpus_size,
                    connection,
                )
                if best_pair is None:
                    break
                pair = (best_pair[0], best_pair[1])
                # A single occurrence cannot create a repeated pair in the next round.
                if best_pair[2] < 2:
                    break
                synthetic = -1 - len(new_value)

                output_path = alternate_path if current_path == corpus_path else corpus_path
                output = np.memmap(
                    output_path,
                    dtype=np.int32,
                    mode="w+",
                    shape=(corpus_size,),
                )
                next_size = self._merge_corpus_pair(
                    corpus,
                    output,
                    corpus_size,
                    pair,
                    synthetic,
                )
                output.flush()
                del output
                del corpus

                left.append(pair[0])
                right.append(pair[1])
                new_value.append(synthetic)
                current_path = output_path
                corpus_size = next_size
                corpus = np.memmap(
                    current_path,
                    dtype=np.int32,
                    mode="r",
                    shape=(corpus_size,),
                )
        finally:
            connection.close()

        del corpus
        return left, right, new_value, original_codepoints

    def _internal_text(self, token: int) -> str:
        if token >= 0:
            return chr(int(token))
        cached = self._internal_text_cache.get(token)
        if cached is not None:
            return cached
        merge_index = self._merge_index.get(token)
        if merge_index is None:
            return self.unk_token
        text = self._internal_text(int(self._merge_left[merge_index])) + self._internal_text(
            int(self._merge_right[merge_index])
        )
        self._internal_text_cache[token] = text
        return text

    def fit(self, texts: Iterable[str] | str, num_merges: int | None = None) -> "JapaneseTokenizer":
        if num_merges is None:
            num_merges = max(0, self._vocab_size_limit - len(self.special_tokens))
        with tempfile.TemporaryDirectory(
            prefix="japanese-tokenizer-fit-",
            dir=self.cache_dir,
        ) as work_dir:
            left, right, new_value, original_codepoints = self._fit_disk_corpus(
                texts,
                num_merges,
                work_dir,
            )

        self._merge_left = np.array(left, dtype=np.int64)
        self._merge_right = np.array(right, dtype=np.int64)
        self._merge_new = np.array(new_value, dtype=np.int64)
        self._merge_index = {
            int(token): index for index, token in enumerate(self._merge_new)
        }
        self._internal_text_cache = {}
        self.merges = [
            (self._internal_text(int(left_token)), self._internal_text(int(right_token)))
            for left_token, right_token in zip(self._merge_left, self._merge_right)
        ]

        vocabulary = set(self.special_tokens)
        for codepoint in original_codepoints:
            vocabulary.add(chr(codepoint))
        for synthetic, left_token, right_token in zip(
            self._merge_new,
            self._merge_left,
            self._merge_right,
        ):
            vocabulary.add(self._internal_text(int(synthetic)))

        ordered = list(self.special_tokens)
        ordered.extend(sorted(vocabulary - set(self.special_tokens))[: self._vocab_size_limit - len(ordered)])
        self._store_vocabulary(ordered)

        codepoint_chars = [token for token in ordered if token and len(token) == 1 and ord(token) > 0]
        self._codepoints = np.array([ord(token) for token in codepoint_chars], dtype=np.int64)
        self._codepoint_ids = np.array(
            [self._token_id(token) for token in codepoint_chars],
            dtype=np.int64,
        )
        synthetic_strings = [self._internal_text(int(token)) for token in self._merge_new]
        self._synthetic = self._merge_new.copy()
        self._synthetic_ids = np.array(
            [
                token_id if (token_id := self._token_id(token)) is not None else self.unk_id
                for token in synthetic_strings
            ],
            dtype=np.int64,
        )
        return self

    def _apply_bpe(self, text: str) -> np.ndarray:
        if len(text) < 256:
            pieces = [ord(char) for char in text]
            for left, right, new_value in zip(
                self._merge_left,
                self._merge_right,
                self._merge_new,
            ):
                merged: list[int] = []
                i = 0
                while i < len(pieces):
                    if i + 1 < len(pieces) and pieces[i] == left and pieces[i + 1] == right:
                        merged.append(int(new_value))
                        i += 2
                    else:
                        merged.append(pieces[i])
                        i += 1
                pieces = merged
            return np.array(pieces, dtype=np.int64)

        sequence = np.array([ord(char) for char in text], dtype=np.int64)
        result, size = _apply_bpe_jit(
            sequence,
            self._merge_left,
            self._merge_right,
            self._merge_new,
        )
        return result[:size]

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("JapaneseTokenizer.encode expects a string")
        self._ensure_character_vocabulary(text)
        internal = self._apply_bpe(text)
        if len(text) < 256:
            synthetic_to_id = {
                int(synthetic): int(token_id)
                for synthetic, token_id in zip(self._synthetic, self._synthetic_ids)
            }
            codepoint_to_id = {
                int(codepoint): int(token_id)
                for codepoint, token_id in zip(self._codepoints, self._codepoint_ids)
            }
            return [
                codepoint_to_id.get(int(token), synthetic_to_id.get(int(token), self.unk_id))
                for token in internal
            ]

        ids = _lookup_internal_jit(
            internal,
            self._codepoints,
            self._codepoint_ids,
            self._synthetic,
            self._synthetic_ids,
            self.unk_id,
        )
        return [int(token_id) for token_id in ids]

    def decode(self, tokens: Sequence[int]) -> str:
        relevant_ids = [token_id for token_id in tokens if token_id not in (self.pad_id, self.bos_id, self.eos_id)]
        if len(relevant_ids) < 256:
            id_to_internal: dict[int, int] = {}
            for codepoint, token_id in zip(self._codepoints, self._codepoint_ids):
                id_to_internal[int(token_id)] = int(codepoint)
            for synthetic, token_id in zip(self._synthetic, self._synthetic_ids):
                id_to_internal[int(token_id)] = int(synthetic)

            parts: list[str] = []

            def expand(current: int) -> None:
                if current >= 0:
                    parts.append(chr(current))
                    return
                matches = np.flatnonzero(self._merge_new == current)
                if matches.size == 0:
                    parts.append(self.unk_token)
                    return
                merge_index = int(matches[0])
                expand(int(self._merge_left[merge_index]))
                expand(int(self._merge_right[merge_index]))

            for token_id in relevant_ids:
                expand(id_to_internal.get(token_id, -999999))
            return "".join(parts)

        id_max = max(
            [self.unk_id, *relevant_ids, *self._codepoint_ids.tolist(), *self._synthetic_ids.tolist()],
            default=0,
        )
        id_to_internal = np.full(id_max + 1, -1, dtype=np.int64)
        for i, token in enumerate(self._codepoints):
            id_to_internal[self._codepoint_ids[i]] = token
        for i, token in enumerate(self._synthetic):
            id_to_internal[self._synthetic_ids[i]] = token

        internals = np.empty(len(relevant_ids), dtype=np.int64)
        for i, token_id in enumerate(relevant_ids):
            internals[i] = id_to_internal[token_id] if token_id < id_to_internal.size else -1

        expanded, size = _expand_internal_jit(
            internals,
            self._merge_left,
            self._merge_right,
            self._merge_new,
        )
        chars: list[str] = []
        for codepoint in expanded[:size]:
            if codepoint >= 0:
                chars.append(chr(int(codepoint)))
            elif int(codepoint) in self._merge_new:
                chars.append(self._internal_text(int(codepoint)))
        return "".join(chars)

    @classmethod
    def load(
        cls,
        stm: io.IOBase,
        cache_dir: str | Path = "./data/japanese_tokenizer_cache",
        disk_write_threshold: None | int = 32 * 1024 * 1024,
    ) -> "JapaneseTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "JapaneseTokenizer":
            raise ValueError("invalid JapaneseTokenizer data")
        tokenizer = cls(
            vocab_size=payload["vocab_size"],
            unk_token=payload["unk_token"],
            cache_dir=cache_dir,
            disk_write_threshold=disk_write_threshold,
        )
        ordered_tokens = [
            payload["id_to_token"][token_id]
            for token_id in range(len(payload["id_to_token"]))
        ]
        tokenizer._store_vocabulary(ordered_tokens)
        tokenizer.merges = [tuple(merge) for merge in payload["merges"]]
        tokenizer._merge_left = np.array(payload["merge_left"], dtype=np.int64)
        tokenizer._merge_right = np.array(payload["merge_right"], dtype=np.int64)
        tokenizer._merge_new = np.array(payload["merge_new"], dtype=np.int64)
        tokenizer._merge_index = {
            int(token): index for index, token in enumerate(tokenizer._merge_new)
        }
        tokenizer._internal_text_cache = {}
        tokenizer._codepoints = np.array(payload["codepoints"], dtype=np.int64)
        tokenizer._codepoint_ids = np.array(payload["codepoint_ids"], dtype=np.int64)
        tokenizer._synthetic = np.array(payload["synthetic"], dtype=np.int64)
        tokenizer._synthetic_ids = np.array(payload["synthetic_ids"], dtype=np.int64)
        return tokenizer

    def dump(self, stm: io.IOBase) -> io.IOBase:
        pickle.dump(
            {
                "type": "JapaneseTokenizer",
                "vocab_size": self._vocab_size_limit,
                "unk_token": self.unk_token,
                "token_to_id": self._vocabulary_by_token(),
                "id_to_token": self._vocabulary_by_id(),
                "merges": self.merges,
                "merge_left": self._merge_left.tolist(),
                "merge_right": self._merge_right.tolist(),
                "merge_new": self._merge_new.tolist(),
                "codepoints": self._codepoints.tolist(),
                "codepoint_ids": self._codepoint_ids.tolist(),
                "synthetic": self._synthetic.tolist(),
                "synthetic_ids": self._synthetic_ids.tolist(),
            },
            stm,
        )
        return stm

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            self._cache_temp_dir.cleanup()

    def __enter__(self) -> "JapaneseTokenizer":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
