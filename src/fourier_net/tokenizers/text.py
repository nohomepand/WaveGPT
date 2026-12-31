from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Any, ClassVar
import unicodedata

import numpy as np
from numba import njit, prange

from .tokenizer import (
    BundleManifest,
    DEFAULT_DISK_WRITE_THRESHOLD,
    MAX_MEMORY_BUDGET_BYTES,
    SCHEMA_VERSION,
    TokenIds,
    _Decoder,
    _Encoder,
    _HAS_TORCH,
    canonical_params_hash,
    encode_msgpack_or_json,
    ensure_1d_ids,
    freeze_status,
    is_cuda_available,
    open_disk_cache,
    read_portable_bundle,
    resolve_device,
    write_portable_bundle,
)

if _HAS_TORCH:
    import torch  # type: ignore

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")


_BYTE_TOKEN_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


@njit(cache=True, parallel=True)
def _merge_sequences_and_extract_pairs_jit(
    flat: np.ndarray,
    offsets: np.ndarray,
    left_id: int,
    right_id: int,
    merged_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge (left_id, right_id) -> merged_id across flat sequences in parallel on CPU."""
    n_seq = offsets.size - 1
    out_lengths = np.empty(n_seq, dtype=np.int64)
    out_buf = np.empty(flat.size, dtype=np.int64)
    pair_buf = np.empty(flat.size, dtype=np.uint64)
    pair_counts_per_seq = np.empty(n_seq, dtype=np.int64)

    for s in prange(n_seq):
        start = offsets[s]
        end = offsets[s + 1]
        write_pos = start
        i = start
        while i < end:
            if i + 1 < end and flat[i] == left_id and flat[i + 1] == right_id:
                out_buf[write_pos] = merged_id
                i += 2
            else:
                out_buf[write_pos] = flat[i]
                i += 1
            write_pos += 1
        length = write_pos - start
        out_lengths[s] = length
        if length >= 2:
            pc = length - 1
            pair_counts_per_seq[s] = pc
            for k in range(pc):
                lv = np.uint64(out_buf[start + k] & 0xFFFFFFFF)
                rv = np.uint64(out_buf[start + k + 1] & 0xFFFFFFFF)
                pair_buf[start + k] = (lv << np.uint64(32)) | rv
        else:
            pair_counts_per_seq[s] = 0

    new_offsets = np.zeros(n_seq + 1, dtype=np.int64)
    total_pairs = 0
    for s in range(n_seq):
        new_offsets[s + 1] = new_offsets[s] + out_lengths[s]
        total_pairs += pair_counts_per_seq[s]

    new_flat = np.empty(new_offsets[n_seq], dtype=np.int64)
    pairs_out = np.empty(total_pairs, dtype=np.uint64)

    pair_offset = 0
    for s in range(n_seq):
        src_start = offsets[s]
        dst_start = new_offsets[s]
        length = out_lengths[s]
        for k in range(length):
            new_flat[dst_start + k] = out_buf[src_start + k]
        pc = pair_counts_per_seq[s]
        for k in range(pc):
            pairs_out[pair_offset + k] = pair_buf[src_start + k]
        pair_offset += pc

    return new_flat, new_offsets, pairs_out


@njit(cache=True, parallel=True)
def _extract_pairs_jit(flat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    n_seq = offsets.size - 1
    pair_counts = np.zeros(n_seq, dtype=np.int64)
    for s in prange(n_seq):
        length = offsets[s + 1] - offsets[s]
        if length >= 2:
            pair_counts[s] = length - 1

    pair_offsets = np.zeros(n_seq + 1, dtype=np.int64)
    for s in range(n_seq):
        pair_offsets[s + 1] = pair_offsets[s] + pair_counts[s]

    pairs = np.empty(pair_offsets[n_seq], dtype=np.uint64)
    for s in prange(n_seq):
        start = offsets[s]
        pc = pair_counts[s]
        po = pair_offsets[s]
        for k in range(pc):
            lv = np.uint64(flat[start + k] & 0xFFFFFFFF)
            rv = np.uint64(flat[start + k + 1] & 0xFFFFFFFF)
            pairs[po + k] = (lv << np.uint64(32)) | rv
    return pairs


@njit(cache=True)
def _apply_merges_jit(
    ids: np.ndarray,
    left_ids: np.ndarray,
    right_ids: np.ndarray,
    merged_ids: np.ndarray,
) -> np.ndarray:
    n = ids.size
    buf = np.empty(n, dtype=np.int64)
    for rank in range(left_ids.size):
        length = ids.size
        write = 0
        i = 0
        while i < length:
            if (
                i + 1 < length
                and ids[i] == left_ids[rank]
                and ids[i + 1] == right_ids[rank]
            ):
                buf[write] = merged_ids[rank]
                write += 1
                i += 2
            else:
                buf[write] = ids[i]
                write += 1
                i += 1
        if write != length:
            ids = np.empty(write, dtype=np.int64)
        for k in range(write):
            ids[k] = buf[k]
    return ids


def _find_best_pair(pairs_np: np.ndarray, device: str, cuda_min_pairs: int = 50000) -> tuple[int, int]:
    """Use torch.unique on CUDA only when pair count exceeds transfer break-even threshold."""
    if device.startswith("cuda") and _HAS_TORCH and pairs_np.size >= cuda_min_pairs:
        pairs_t = torch.from_numpy(pairs_np.view(np.int64)).to(device, non_blocking=False)
        unique_keys, counts = torch.unique(pairs_t, return_counts=True)
        best_pos = int(torch.argmax(counts).item())
        return int(unique_keys[best_pos].item()), int(counts[best_pos].item())

    unique_keys, counts = np.unique(pairs_np, return_counts=True)
    best_pos = int(np.argmax(counts))
    return int(unique_keys[best_pos]), int(counts[best_pos])


def _normalize_text(text: str, norm: str = "NFKC") -> str:
    return unicodedata.normalize(norm, text) if norm else text


class TextEncoder(_Encoder):
    """Online-updatable EN/JP/multilingual subword-merge encoder (Numba CPU + optional CUDA unique)."""

    tokenizer_type: ClassVar[str] = "text_bpe_online_v4"

    def __init__(
        self,
        vocab_size: int = 16000,
        normalization: str = "NFKC",
        min_pair_freq: int = 2,
        fit_chunk_texts: int = 4096,
        device: str = "auto",
        cuda_min_pairs: int = 50000,
        cache_dir: str | Path = "./data/text_encoder_cache",
        disk_write_threshold: int | None = DEFAULT_DISK_WRITE_THRESHOLD,
    ) -> None:
        if vocab_size < len(SPECIAL_TOKENS) + 256:
            raise ValueError("vocab_size must be at least 260")
        self.vocab_size_limit = int(vocab_size)
        self.normalization = normalization
        self.min_pair_freq = int(min_pair_freq)
        self.fit_chunk_texts = max(1, int(fit_chunk_texts))
        self.device = resolve_device(device)
        self.cuda_min_pairs = int(cuda_min_pairs)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_write_threshold = disk_write_threshold

        self._cache_temp_dir = tempfile.TemporaryDirectory(
            prefix="text-encoder-",
            dir=str(self.cache_dir),
        )
        self.cache = open_disk_cache(
            self._cache_temp_dir.name,
            disk_write_threshold=self.disk_write_threshold,
        )

        self.generation = 0
        self._fitted = False
        self._vocab_size = 0
        self._token_to_id: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}

        for tok in SPECIAL_TOKENS:
            self._register_token(tok)
        for b in range(256):
            self._register_token(f"<0x{b:02X}>")

    @staticmethod
    def _token_key(token: str) -> str:
        return "tok:" + json.dumps(token, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _id_key(token_id: int) -> str:
        return f"id:{token_id}"

    @staticmethod
    def _encode_cache_key(generation: int, text: str) -> str:
        return f"enc:{generation}:" + json.dumps(text, ensure_ascii=False, separators=(",", ":"))

    def _get_token_id(self, token: str) -> int | None:
        if token in self._token_to_id:
            return self._token_to_id[token]
        val = self.cache.get(self._token_key(token))
        if val is None:
            return None
        tid = int(val)
        self._token_to_id[token] = tid
        self._id_to_token.setdefault(tid, token)
        return tid

    def _get_token_for_id(self, token_id: int) -> str | None:
        if token_id in self._id_to_token:
            return self._id_to_token[token_id]
        val = self.cache.get(self._id_key(token_id))
        if val is None:
            return None
        token = str(val)
        self._id_to_token[token_id] = token
        self._token_to_id.setdefault(token, token_id)
        return token

    def _register_token(self, token: str) -> int:
        existing = self._get_token_id(token)
        if existing is not None:
            return existing
        if self._vocab_size >= self.vocab_size_limit:
            return 1
        tid = self._vocab_size
        self._vocab_size += 1
        self._token_to_id[token] = tid
        self._id_to_token[tid] = token
        return tid

    def _text_to_pieces(self, text: str, *, register_new: bool = False) -> list[str]:
        normed = _normalize_text(text, self.normalization)
        pieces: list[str] = []
        for ch in normed:
            codepoint = ord(ch)
            if codepoint < 128:
                pieces.append(f"<0x{codepoint:02X}>")
            elif register_new:
                pieces.append(ch)
                if self._get_token_id(ch) is None and self._vocab_size < self.vocab_size_limit:
                    self._register_token(ch)
            elif self._get_token_id(ch) is not None:
                pieces.append(ch)
            else:
                # Encoding must not grow the vocabulary after training.
                # Represent an unseen character as its UTF-8 bytes, which
                # are already in the vocabulary as byte tokens.
                pieces.extend(f"<0x{byte:02X}>" for byte in ch.encode("utf-8"))
        return pieces

    def _apply_merges(self, pieces: list[str]) -> list[str]:
        if not pieces:
            return pieces

        ids = np.empty(len(pieces), dtype=np.int64)
        for index, piece in enumerate(pieces):
            tid = self._get_token_id(piece)
            ids[index] = tid if tid is not None else 1
        if not self._merges:
            return pieces

        left_ids = np.empty(len(self._merges), dtype=np.int64)
        right_ids = np.empty(len(self._merges), dtype=np.int64)
        merged_ids = np.empty(len(self._merges), dtype=np.int64)
        for rank, (left, right) in enumerate(self._merges):
            left_ids[rank] = self._get_token_id(left) or 1
            right_ids[rank] = self._get_token_id(right) or 1
            merged_ids[rank] = self._get_token_id(left + right) or 1

        merged = _apply_merges_jit(ids, left_ids, right_ids, merged_ids)
        return [self._get_token_for_id(int(tid)) or "<unk>" for tid in merged]

    def _fit_chunk(self, texts: list[str]) -> bool:
        seq_ids: list[np.ndarray] = []
        id_to_tok_local: dict[int, str] = {}

        for text in texts:
            pieces = self._apply_merges(
                self._text_to_pieces(text, register_new=True)
            )
            if not pieces:
                continue
            arr = np.empty(len(pieces), dtype=np.int64)
            for idx, p in enumerate(pieces):
                tid = self._register_token(p)
                arr[idx] = tid
                if tid not in id_to_tok_local:
                    id_to_tok_local[tid] = p
            seq_ids.append(arr)

        if not seq_ids:
            return False

        offsets = np.zeros(len(seq_ids) + 1, dtype=np.int64)
        for i, arr in enumerate(seq_ids):
            offsets[i + 1] = offsets[i] + arr.size
        flat = np.concatenate(seq_ids)
        pairs = _extract_pairs_jit(flat, offsets)

        while self._vocab_size < self.vocab_size_limit and pairs.size > 0:
            best_key, best_freq = _find_best_pair(pairs, self.device, self.cuda_min_pairs)
            if best_freq < self.min_pair_freq:
                break

            left_id = best_key >> 32
            right_id = best_key & 0xFFFFFFFF

            left_tok = id_to_tok_local.get(left_id) or self._get_token_for_id(left_id)
            right_tok = id_to_tok_local.get(right_id) or self._get_token_for_id(right_id)
            if left_tok is None or right_tok is None:
                break

            pair = (left_tok, right_tok)
            if pair in self._merge_ranks:
                break

            merged_tok = left_tok + right_tok
            rank = len(self._merges)
            self._merges.append(pair)
            self._merge_ranks[pair] = rank
            merged_id = self._register_token(merged_tok)
            id_to_tok_local[merged_id] = merged_tok

            flat, offsets, pairs = _merge_sequences_and_extract_pairs_jit(
                flat,
                offsets,
                left_id,
                right_id,
                merged_id,
            )
        return True

    def fit(self, data: Any) -> None:
        iterable = [data] if isinstance(data, str) else data
        chunk: list[str] = []
        any_fitted = False

        for item in iterable:
            if not isinstance(item, str) or not item:
                continue
            chunk.append(item)
            if len(chunk) >= self.fit_chunk_texts:
                if self._fit_chunk(chunk):
                    any_fitted = True
                chunk.clear()

        if chunk and self._fit_chunk(chunk):
            any_fitted = True

        if any_fitted:
            self._fitted = True
            self.generation += 1
            self.cache.set("meta:generation", self.generation)
            self.cache.set("meta:vocab_size", self._vocab_size)
            self.cache.set("meta:fitted", True)

    def encode(self, data: Any) -> TokenIds:
        if not isinstance(data, str):
            raise TypeError("TextEncoder.encode expects str")
        ekey = self._encode_cache_key(self.generation, data)
        cached = self.cache.get(ekey)
        if cached is not None:
            return np.asarray(json.loads(str(cached)), dtype=np.int64)
        pieces = self._apply_merges(
            self._text_to_pieces(data, register_new=False)
        )
        ids = [
            tid if (tid := self._get_token_id(p)) is not None else 1
            for p in pieces
        ]
        self.cache.set(ekey, json.dumps(ids, separators=(",", ":")))
        return np.asarray(ids, dtype=np.int64)

    def getDecoder(self) -> "TextDecoder":
        params = {
            "vocab_size_limit": self.vocab_size_limit,
            "normalization": self.normalization,
            "min_pair_freq": self.min_pair_freq,
        }
        decode_meta = {
            "special_tokens": list(SPECIAL_TOKENS),
            "fitted": self._fitted,
        }
        manifest = BundleManifest(
            schema_version=SCHEMA_VERSION,
            tokenizer_type=self.tokenizer_type,
            params_hash=canonical_params_hash(params),
            generation=self.generation,
            vocab_size=self.vocab_size,
            serialization="json",
            params=params,
            decode_meta=decode_meta,
        )
        id_to_token = {
            tid: tok
            for tid in range(self._vocab_size)
            if (tok := self._get_token_for_id(tid)) is not None
        }
        return TextDecoder(
            manifest=manifest,
            id_to_token=id_to_token,
            merges=list(self._merges),
            fitted=self._fitted,
        )

    @classmethod
    def load(cls, path: Path | str, *, cache_dir: Path | None = None) -> "TextEncoder":
        manifest, payload, _, _ = read_portable_bundle(path, cls.tokenizer_type)
        params = manifest.params
        encoder = cls(
            vocab_size=int(params.get("vocab_size_limit", manifest.vocab_size)),
            normalization=str(params.get("normalization", "NFKC")),
            min_pair_freq=int(params.get("min_pair_freq", 2)),
            cache_dir=cache_dir or "./data/text_encoder_cache",
        )
        id_to_token = {int(k): str(v) for k, v in payload["id_to_token"].items()}
        for tid, token in id_to_token.items():
            encoder._token_to_id[token] = tid
            encoder._id_to_token[tid] = token
            encoder.cache.set(encoder._token_key(token), tid)
            encoder.cache.set(encoder._id_key(tid), token)
        encoder._vocab_size = max(
            encoder._vocab_size,
            max(id_to_token.keys(), default=-1) + 1,
        )
        encoder._merges = [(str(pair[0]), str(pair[1])) for pair in payload["merges"]]
        encoder._merge_ranks = {
            pair: rank for rank, pair in enumerate(encoder._merges)
        }
        encoder._fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        encoder.generation = manifest.generation
        encoder.cache.set("meta:generation", encoder.generation)
        encoder.cache.set("meta:vocab_size", encoder._vocab_size)
        encoder.cache.set("meta:fitted", encoder._fitted)
        return encoder

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def status(self) -> Mapping[str, Any]:
        return {
            "tokenizer_type": self.tokenizer_type,
            "fitted": self._fitted,
            "generation": self.generation,
            "vocab_size": self.vocab_size,
            "vocab_size_limit": self.vocab_size_limit,
            "normalization": self.normalization,
            "merges": len(self._merges),
            "fit_chunk_texts": self.fit_chunk_texts,
            "device": self.device,
            "cuda_available": is_cuda_available(),
            "memory_budget_bytes": MAX_MEMORY_BUDGET_BYTES,
            "disk_write_threshold": self.disk_write_threshold,
        }

    def save(self, path: Path | str) -> None:
        id_to_token = {
            str(tid): tok
            for tid in range(self._vocab_size)
            if (tok := self._get_token_for_id(tid)) is not None
        }
        params = {
            "vocab_size_limit": self.vocab_size_limit,
            "normalization": self.normalization,
            "min_pair_freq": self.min_pair_freq,
        }
        decode_meta = {
            "special_tokens": list(SPECIAL_TOKENS),
            "fitted": self._fitted,
        }
        payload_obj = {
            "fitted": self._fitted,
            "id_to_token": id_to_token,
            "merges": [[l, r] for l, r in self._merges],
        }
        payload_bytes, fmt = encode_msgpack_or_json(payload_obj)
        manifest = BundleManifest(
            schema_version=SCHEMA_VERSION,
            tokenizer_type=self.tokenizer_type,
            params_hash=canonical_params_hash(params),
            generation=self.generation,
            vocab_size=self.vocab_size,
            serialization=fmt,
            params=params,
            decode_meta=decode_meta,
        )
        write_portable_bundle(path, manifest, payload_bytes)

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            self._cache_temp_dir.cleanup()

    def __enter__(self) -> "TextEncoder":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class TextDecoder(_Decoder):
    tokenizer_type: ClassVar[str] = "text_bpe_online_v4"

    def __init__(
        self,
        manifest: BundleManifest,
        id_to_token: dict[int, str],
        merges: list[tuple[str, str]],
        *,
        fitted: bool = True,
    ) -> None:
        self._manifest = manifest
        self._id_to_token = dict(id_to_token)
        self._merges = list(merges)
        self._fitted = bool(fitted)
        self._status = freeze_status(
            {
                "tokenizer_type": manifest.tokenizer_type,
                "params_hash": manifest.params_hash,
                "generation": manifest.generation,
                "vocab_size": manifest.vocab_size,
                "serialization": manifest.serialization,
                "merges": len(self._merges),
                "fitted": self._fitted,
                "hydrated_in_memory": True,
            }
        )

    @classmethod
    def load(cls, path: Path | str, *, cache_dir: Path | None = None) -> "TextDecoder":
        manifest, payload, _, _ = read_portable_bundle(path, cls.tokenizer_type)
        id_to_token = {int(k): str(v) for k, v in payload["id_to_token"].items()}
        merges = [(str(pair[0]), str(pair[1])) for pair in payload["merges"]]
        fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        return cls(
            manifest=manifest,
            id_to_token=id_to_token,
            merges=merges,
            fitted=fitted,
        )

    def decode(self, ids: TokenIds) -> str:
        if not self._fitted:
            raise RuntimeError("Cannot decode from an unfitted TextEncoder bundle")
        arr = ensure_1d_ids(ids)
        skip = {0, 2, 3}
        out: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in arr.tolist():
            if tid in skip:
                continue
            tok = self._id_to_token.get(int(tid), "<unk>")
            # Merged tokens may contain literal text and byte markers in
            # the same token, e.g. "ユーザー<0x3A><0x20>". Expand every
            # byte marker instead of only whole-token byte sequences.
            pos = 0
            for match in _BYTE_TOKEN_RE.finditer(tok):
                literal = tok[pos:match.start()]
                if literal:
                    flush_bytes()
                    out.append(literal)
                byte_buf.append(int(match.group(1), 16))
                pos = match.end()
            literal = tok[pos:]
            if literal:
                flush_bytes()
                out.append(literal)
        flush_bytes()
        return "".join(out)

    @property
    def status(self) -> MappingProxyType[str, Any]:
        return self._status
