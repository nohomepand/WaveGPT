import io
import pickle
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from numba import njit

from .base import _Tokenizer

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

    def __init__(self, vocab_size: int = 8000, unk_token: str = "<unk>"):
        if vocab_size < 4:
            raise ValueError("vocab_size must be at least 4")
        self._vocab_size_limit = vocab_size
        self.unk_token = unk_token
        self.special_tokens = ("<pad>", "<unk>", "<bos>", "<eos>")
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = range(4)
        self.token_to_id: dict[str, int] = {
            token: token_id for token_id, token in enumerate(self.special_tokens)
        }
        self.id_to_token = {token_id: token for token, token_id in self.token_to_id.items()}
        self.merges: list[tuple[str, str]] = []
        self._merge_left = np.empty(0, dtype=np.int64)
        self._merge_right = np.empty(0, dtype=np.int64)
        self._merge_new = np.empty(0, dtype=np.int64)
        self._codepoints = np.empty(0, dtype=np.int64)
        self._codepoint_ids = np.empty(0, dtype=np.int64)
        self._synthetic = np.empty(0, dtype=np.int64)
        self._synthetic_ids = np.empty(0, dtype=np.int64)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def _ensure_character_vocabulary(self, text: str) -> None:
        """Register unseen characters for unfitted character-tokenizer fallback."""
        changed = False
        for char in text:
            if char not in self.token_to_id and len(self.token_to_id) < self._vocab_size_limit:
                self.token_to_id[char] = len(self.token_to_id)
                changed = True
        if not changed:
            return

        self.id_to_token = {token_id: token for token, token_id in self.token_to_id.items()}
        codepoint_chars = [
            token
            for token in self.token_to_id
            if token not in self.special_tokens and len(token) == 1
        ]
        self._codepoints = np.array([ord(token) for token in codepoint_chars], dtype=np.int64)
        self._codepoint_ids = np.array(
            [self.token_to_id[token] for token in codepoint_chars],
            dtype=np.int64,
        )

    @staticmethod
    def _flat_offsets(corpus: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        offsets = np.zeros(len(corpus) + 1, dtype=np.int64)
        for i, sequence in enumerate(corpus):
            offsets[i + 1] = offsets[i] + sequence.size
        flat = np.concatenate(corpus) if corpus else np.empty(0, dtype=np.int64)
        return flat, offsets

    def _internal_text(self, token: int) -> str:
        if token >= 0:
            return chr(int(token))
        if token in self._merge_new:
            index = int(np.flatnonzero(self._merge_new == token)[0])
            parts: list[str] = []

            def expand(current: int) -> None:
                if current >= 0:
                    parts.append(chr(int(current)))
                    return
                matches = np.flatnonzero(self._merge_new == current)
                if matches.size == 0:
                    parts.append(self.unk_token)
                    return
                merge_index = int(matches[0])
                expand(int(self._merge_left[merge_index]))
                expand(int(self._merge_right[merge_index]))

            expand(token)
            return "".join(parts)
        return self.unk_token

    def fit(self, texts: Iterable[str], num_merges: int | None = None) -> "JapaneseTokenizer":
        texts = list(texts)
        corpus = [[ord(char) for char in text] for text in texts if text]
        if not corpus:
            raise ValueError("texts must contain at least one non-empty string")

        if num_merges is None:
            num_merges = max(0, self._vocab_size_limit - len(self.special_tokens))

        left: list[int] = []
        right: list[int] = []
        new_value: list[int] = []

        for _ in range(min(num_merges, self._vocab_size_limit - len(self.special_tokens))):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in corpus:
                for left_codepoint, right_codepoint in zip(sequence[:-1], sequence[1:]):
                    pair_counts[(left_codepoint, right_codepoint)] += 1
            if not pair_counts:
                break

            pair = max(pair_counts, key=lambda candidate: (pair_counts[candidate], candidate))
            if pair_counts[pair] <= 0:
                break

            synthetic = -1 - len(new_value)
            for i, sequence in enumerate(corpus):
                merged: list[int] = []
                j = 0
                while j < len(sequence):
                    if j + 1 < len(sequence) and (sequence[j], sequence[j + 1]) == pair:
                        merged.append(synthetic)
                        j += 2
                    else:
                        merged.append(sequence[j])
                        j += 1
                corpus[i] = merged

            left.append(pair[0])
            right.append(pair[1])
            new_value.append(synthetic)

        self._merge_left = np.array(left, dtype=np.int64)
        self._merge_right = np.array(right, dtype=np.int64)
        self._merge_new = np.array(new_value, dtype=np.int64)
        self.merges = [
            (self._internal_text(int(left_token)), self._internal_text(int(right_token)))
            for left_token, right_token in zip(self._merge_left, self._merge_right)
        ]

        vocabulary = set(self.special_tokens)
        original_codepoints: set[int] = set()
        for text in texts:
            for char in text:
                original_codepoints.add(ord(char))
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
        self.token_to_id = {token: token_id for token_id, token in enumerate(ordered)}
        self.id_to_token = {token_id: token for token, token_id in self.token_to_id.items()}

        codepoint_chars = [token for token in ordered if token and len(token) == 1 and ord(token) > 0]
        self._codepoints = np.array([ord(token) for token in codepoint_chars], dtype=np.int64)
        self._codepoint_ids = np.array([self.token_to_id[token] for token in codepoint_chars], dtype=np.int64)
        synthetic_strings = [self._internal_text(int(token)) for token in self._merge_new]
        self._synthetic = self._merge_new.copy()
        self._synthetic_ids = np.array(
            [self.token_to_id.get(token, self.unk_id) for token in synthetic_strings],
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
                int(synthetic): self.token_to_id.get(self._internal_text(int(synthetic)), self.unk_id)
                for synthetic in self._synthetic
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
    def load(cls, stm: io.IOBase) -> "JapaneseTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "JapaneseTokenizer":
            raise ValueError("invalid JapaneseTokenizer data")
        tokenizer = cls(vocab_size=payload["vocab_size"], unk_token=payload["unk_token"])
        tokenizer.token_to_id = payload["token_to_id"]
        tokenizer.id_to_token = payload["id_to_token"]
        tokenizer.merges = [tuple(merge) for merge in payload["merges"]]
        tokenizer._merge_left = np.array(payload["merge_left"], dtype=np.int64)
        tokenizer._merge_right = np.array(payload["merge_right"], dtype=np.int64)
        tokenizer._merge_new = np.array(payload["merge_new"], dtype=np.int64)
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
                "token_to_id": self.token_to_id,
                "id_to_token": self.id_to_token,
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
