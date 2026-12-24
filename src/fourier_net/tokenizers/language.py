import json
import io
import pickle
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from diskcache_rs import Cache
from numba import njit

from .base import _Tokenizer


@njit(cache=True)
def _find_child(prefixes: np.ndarray, chars: np.ndarray, count: int, prefix_id: int, char: int) -> int:
    for token_id in range(1, count):
        if prefixes[token_id] == prefix_id and chars[token_id] == char:
            return token_id
    return -1


@njit(cache=True)
def _lz78_encode_jit(
    codepoints: np.ndarray,
    initial_prefixes: np.ndarray,
    initial_chars: np.ndarray,
    initial_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    text_length = codepoints.size
    capacity = initial_count + text_length + 2
    prefixes = np.full(capacity, -1, dtype=np.int64)
    chars = np.full(capacity, -1, dtype=np.int64)
    for token_id in range(initial_count):
        prefixes[token_id] = initial_prefixes[token_id]
        chars[token_id] = initial_chars[token_id]

    # prefix 0 is root and entries 1..initial_count-1 are the known dictionary.
    dict_count = initial_count
    prefixes[0] = -1
    chars[0] = -1

    out_prefix = np.full(text_length + 1, -1, dtype=np.int64)
    out_char = np.full(text_length + 1, -1, dtype=np.int64)
    out_token = np.full(text_length + 1, -1, dtype=np.int64)
    i = 0
    output_count = 0

    while i < text_length:
        prefix_id = 0
        j = i
        while j < text_length:
            child = _find_child(prefixes, chars, dict_count, prefix_id, int(codepoints[j]))
            if child < 0:
                break
            prefix_id = child
            j += 1

        if j < text_length:
            char = int(codepoints[j])
            out_prefix[output_count] = prefix_id
            out_char[output_count] = char
            out_token[output_count] = dict_count
            prefixes[dict_count] = prefix_id
            chars[dict_count] = char
            dict_count += 1
            output_count += 1
            i = j + 1
        else:
            out_prefix[output_count] = prefix_id
            out_char[output_count] = -1
            out_token[output_count] = prefix_id
            output_count += 1
            i = text_length

    return (
        out_prefix[:output_count],
        out_char[:output_count],
        out_token[:output_count],
        dict_count,
    )


@njit(cache=True)
def _decode_lz78_jit(
    tokens: np.ndarray,
    prefixes: np.ndarray,
    chars: np.ndarray,
) -> tuple[np.ndarray, int]:
    output = np.empty(tokens.size * prefixes.size + 1, dtype=np.int64)
    output_size = 0
    chain = np.empty(prefixes.size, dtype=np.int64)

    for token_index in range(tokens.size):
        token_id = int(tokens[token_index])
        if token_id == 0:
            continue
        if token_id < 0 or token_id >= prefixes.size:
            output[0] = -2
            return output[:1], 1

        chain_size = 0
        current = token_id
        while current > 0:
            if chain_size >= prefixes.size:
                output[0] = -2
                return output[:1], 1
            chain[chain_size] = current
            chain_size += 1
            current = prefixes[current]

        for chain_index in range(chain_size - 1, -1, -1):
            entry_id = int(chain[chain_index])
            if chars[entry_id] < 0:
                output[0] = -2
                return output[:1], 1
            output[output_size] = chars[entry_id]
            output_size += 1

    return output[:output_size], output_size


class LanguageTokenizer(_Tokenizer):
    """LZ78-style dictionary tokenizer for arbitrary text.

    The dictionary is extended sequentially for each (prefix ID, character)
    pair. Pair-to-ID and ID-to-pair mappings are kept in an on-disk KV cache
    (diskcache-rs), with in-memory dictionaries used as a fast tier.
    """

    def __init__(
        self,
        cache_dir: str | Path = "./data/dual_spectral_diffusion_v2_tokens",
        vocab_size: int | None = None,
        disk_write_threshold: None | int = 32 * 1024 * 1024, # in-memory cache,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.parent.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(str(self.cache_dir), disk_write_threshold=disk_write_threshold)
        self._vocab_size_limit = vocab_size
        self._lock = threading.RLock()
        self._pair_to_id: dict[tuple[int, str], int] = {(0, ""): 0}
        self._id_to_pair: dict[int, tuple[int, str]] = {0: (0, "")}

        cached_next = self.cache.get("meta.next_id")
        cache_keys = list(self.cache.keys())
        id_keys = [
            int(key[len("id.") :])
            for key in cache_keys
            if isinstance(key, str)
            and key.startswith("id.")
            and key[len("id.") :].isdigit()
        ]
        derived_next = max(id_keys, default=0) + 1
        self._next_id = int(cached_next) if cached_next is not None else derived_next

        # Load only cached mappings already present in memory, avoiding a full
        # cache scan on every construction.
        for key in cache_keys:
            if not isinstance(key, str) or not key.startswith("pair."):
                continue
            pair_id = self.cache.get(key)
            try:
                pair = tuple(json.loads(key[len("pair.") :]))
                if len(pair) == 2:
                    prefix_id = int(pair[0])
                    char = str(pair[1])
                    self._pair_to_id[(prefix_id, char)] = int(pair_id)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

        for key in cache_keys:
            if not isinstance(key, str) or not key.startswith("id."):
                continue
            pair = self.cache.get(key)
            try:
                decoded = tuple(json.loads(pair))
                if len(decoded) == 2:
                    self._id_to_pair[int(key[len("id.") :])] = (int(decoded[0]), str(decoded[1]))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

        if "meta.next_id" not in cache_keys:
            self.cache.set("meta.next_id", self._next_id)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_pair)

    @staticmethod
    def _pair_key(prefix_id: int, char: str) -> str:
        return "pair." + json.dumps([prefix_id, char], ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _id_key(token_id: int) -> str:
        return f"id.{token_id}"

    @staticmethod
    def _id_pair_value(prefix_id: int, char: str) -> str:
        return json.dumps([prefix_id, char], ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _phrase_key(token_id: int) -> str:
        return f"phrase.{token_id}"

    def get_phrase(self, token_id: int) -> str:
        """Return the expanded n-gram phrase for a token ID."""
        if token_id == 0:
            return ""
        cached = self.cache.get(self._phrase_key(int(token_id)))
        if isinstance(cached, str):
            return cached
        phrase = self._id_to_phrase(int(token_id))
        self.cache.set(self._phrase_key(int(token_id)), phrase)
        return phrase

    def materialize_phrase_cache(self) -> int:
        """Populate human-readable phrase.{id} entries for all known IDs."""
        count = 0
        for token_id in sorted(self._id_to_pair):
            if token_id == 0:
                continue
            if not isinstance(self.cache.get(self._phrase_key(token_id)), str):
                self.get_phrase(token_id)
            count += 1
        return count

    def close(self) -> None:
        self.cache.close()

    def __enter__(self) -> "LanguageTokenizer":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def fit(self, texts: Iterable[str] | str) -> "LanguageTokenizer":
        if isinstance(texts, str):
            texts = [texts]
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("LanguageTokenizer.fit expects text strings")
            self.encode(text)
        return self

    def _cached_id(self, prefix_id: int, char: str) -> int | None:
        pair = (prefix_id, char)
        cached = self._pair_to_id.get(pair)
        if cached is not None:
            return cached

        cached = self.cache.get(self._pair_key(prefix_id, char))
        if cached is not None:
            cached = int(cached)
            self._pair_to_id[pair] = cached
            return cached
        return None

    def _assign_id(self, prefix_id: int, char: str) -> int:
        if self._vocab_size_limit is not None and self._next_id >= self._vocab_size_limit:
            raise ValueError(
                f"vocab_size={self._vocab_size_limit} would be exceeded "
                f"(next token ID={self._next_id})"
            )

        token_id = self._next_id
        pair = (prefix_id, char)
        self._next_id += 1
        self._pair_to_id[pair] = token_id
        self._id_to_pair[token_id] = pair
        phrase = self._id_to_phrase(prefix_id) + char
        self.cache.set(self._pair_key(prefix_id, char), token_id)
        self.cache.set(self._id_key(token_id), self._id_pair_value(prefix_id, char))
        self.cache.set(self._phrase_key(token_id), phrase)
        self.cache.set("meta.next_id", self._next_id)
        return token_id

    def _id_to_phrase(self, token_id: int) -> str:
        if token_id == 0:
            return ""

        reversed_chars: list[str] = []
        current_id = int(token_id)
        visited: set[int] = set()
        while current_id != 0:
            if current_id in visited:
                raise ValueError(f"Cyclic prefix reference at token ID {current_id}")
            visited.add(current_id)

            pair = self._id_to_pair.get(current_id)
            if pair is None:
                raw = self.cache.get(self._id_key(current_id))
                if raw is None:
                    raise KeyError(f"Unknown token ID: {current_id}")
                decoded = json.loads(raw)
                pair = (int(decoded[0]), str(decoded[1]))
                self._id_to_pair[current_id] = pair

            prefix_id, char = pair
            if prefix_id < 0 or (prefix_id != 0 and prefix_id >= self._next_id):
                raise ValueError(
                    f"Invalid prefix ID {prefix_id} for token ID {current_id}"
                )
            reversed_chars.append(char)
            current_id = prefix_id

        return "".join(reversed(reversed_chars))

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("LanguageTokenizer.encode expects a string")

        with self._lock:
            known_global_ids = sorted(token_id for token_id in self._id_to_pair if token_id > 0)
            temp_to_global = {0: 0}
            global_to_temp = {0: 0}
            initial_prefixes = np.zeros(len(known_global_ids) + 1, dtype=np.int64)
            initial_chars = np.full(len(known_global_ids) + 1, -1, dtype=np.int64)

            for temp_id, global_id in enumerate(known_global_ids, start=1):
                temp_to_global[temp_id] = global_id
                global_to_temp[global_id] = temp_id

            for temp_id, global_id in enumerate(known_global_ids, start=1):
                prefix_global, char = self._id_to_pair[global_id]
                initial_prefixes[temp_id] = global_to_temp.get(prefix_global, 0)
                initial_chars[temp_id] = ord(char)

            out_prefix, out_char, out_token, _ = _lz78_encode_jit(
                np.array([ord(char) for char in text], dtype=np.int64),
                initial_prefixes,
                initial_chars,
                len(known_global_ids) + 1,
            )

            tokens: list[int] = []
            for prefix_temp, char_codepoint, token_temp in zip(out_prefix, out_char, out_token):
                prefix_temp = int(prefix_temp)
                char_codepoint = int(char_codepoint)
                token_temp = int(token_temp)

                if char_codepoint < 0:
                    global_id = temp_to_global.get(token_temp)
                    if global_id is None:
                        raise RuntimeError("JIT LZ78 emitted an unmapped existing token")
                    tokens.append(global_id)
                    continue

                prefix_global = temp_to_global.get(prefix_temp)
                if prefix_global is None:
                    raise RuntimeError("JIT LZ78 emitted an unmapped prefix")
                char = chr(char_codepoint)
                token_id = self._cached_id(prefix_global, char)
                if token_id is None:
                    token_id = self._assign_id(prefix_global, char)

                temp_to_global[token_temp] = token_id
                tokens.append(token_id)
            return tokens

    def decode(self, tokens: Iterable[int]) -> str:
        with self._lock:
            token_array = np.array([int(token_id) for token_id in tokens], dtype=np.int64)
            if token_array.size == 0:
                return ""

            max_id = int(token_array.max())
            max_known_id = max(self._id_to_pair, default=0)
            max_id = max(max_id, max_known_id)
            prefixes = np.full(max_id + 1, -1, dtype=np.int64)
            chars = np.full(max_id + 1, -1, dtype=np.int64)
            prefixes[0] = 0
            chars[0] = -1

            for token_id, (prefix_id, char) in self._id_to_pair.items():
                if 0 <= token_id <= max_id:
                    prefixes[token_id] = prefix_id
                    chars[token_id] = ord(char) if char else -1

            codepoints, output_size = _decode_lz78_jit(token_array, prefixes, chars)
            if output_size == 1 and codepoints.size == 1 and int(codepoints[0]) == -2:
                raise ValueError("Unknown or invalid token ID")
            return "".join(chr(int(codepoint)) for codepoint in codepoints[:output_size])

    def encode_many(self, texts: Iterable[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    @classmethod
    def load(cls, stm: io.IOBase) -> "LanguageTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "LanguageTokenizer":
            raise ValueError("invalid LanguageTokenizer data")
        tokenizer = cls(cache_dir=payload["cache_dir"], vocab_size=payload["vocab_size"])
        tokenizer._pair_to_id = {
            (int(prefix_id), str(char)): int(token_id)
            for (prefix_id, char), token_id in payload["pair_to_id"].items()
        }
        tokenizer._id_to_pair = {
            int(token_id): (int(prefix_id), str(char))
            for token_id, (prefix_id, char) in payload["id_to_pair"].items()
        }
        tokenizer._next_id = int(payload["next_id"])
        tokenizer.cache.set("meta.next_id", tokenizer._next_id)
        for (prefix_id, char), token_id in tokenizer._pair_to_id.items():
            tokenizer.cache.set(
                tokenizer._pair_key(prefix_id, char),
                token_id,
            )
        for token_id, (prefix_id, char) in tokenizer._id_to_pair.items():
            tokenizer.cache.set(
                tokenizer._id_key(token_id),
                tokenizer._id_pair_value(prefix_id, char),
            )
            tokenizer.cache.set(
                tokenizer._phrase_key(token_id),
                tokenizer._id_to_phrase(token_id),
            )
        return tokenizer

    def dump(self, stm: io.IOBase) -> io.IOBase:
        pickle.dump(
            {
                "type": "LanguageTokenizer",
                "cache_dir": str(self.cache_dir),
                "vocab_size": self._vocab_size_limit,
                "pair_to_id": dict(self._pair_to_id),
                "id_to_pair": dict(self._id_to_pair),
                "next_id": self._next_id,
            },
            stm,
        )
        return stm

