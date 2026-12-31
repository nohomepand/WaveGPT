from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, ClassVar
import zipfile

import numpy as np
from numpy.typing import NDArray

TokenIds = NDArray[np.int64]
SCHEMA_VERSION = 4
DEFAULT_DISK_WRITE_THRESHOLD = 32 * 1024 * 1024  # 32 MiB
MAX_MEMORY_BUDGET_BYTES = 5 * 1024**3  # 5 GiB

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

_DCT_BASIS_CACHE: dict[tuple[str, int, int, str, str], Any] = {}


def is_cuda_available() -> bool:
    return bool(_HAS_TORCH and torch.cuda.is_available())


def resolve_device(device: str | None = None) -> str:
    """Resolve 'auto', 'cuda', or 'cpu' safely."""
    if device is None or device == "auto":
        return "cuda" if is_cuda_available() else "cpu"
    if device.startswith("cuda") and not is_cuda_available():
        return "cpu"
    return device


def canonical_params_hash(params: Mapping[str, Any]) -> str:
    raw = json.dumps(
        params,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def freeze_status(status: Mapping[str, Any]) -> MappingProxyType[str, Any]:
    return MappingProxyType(dict(status))


def open_disk_cache(
    cache_dir: Path | str,
    disk_write_threshold: int | None = DEFAULT_DISK_WRITE_THRESHOLD,
) -> Any:
    """Open diskcache_rs.Cache with disk_write_threshold."""
    from diskcache_rs import Cache  # type: ignore

    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    return Cache(str(path), disk_write_threshold=disk_write_threshold)


def _canonicalize_for_serialization(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {
            key: _canonicalize_for_serialization(obj[key])
            for key in sorted(obj, key=lambda key: str(key))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_serialization(value) for value in obj]
    return obj


def encode_msgpack_or_json(obj: Any) -> tuple[bytes, str]:
    obj = _canonicalize_for_serialization(obj)
    try:
        import msgpack  # type: ignore

        return msgpack.packb(obj, use_bin_type=True), "msgpack"
    except ImportError:
        return (
            json.dumps(
                obj,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
            "json",
        )


def decode_msgpack_or_json(data: bytes, fmt: str) -> Any:
    if fmt == "msgpack":
        import msgpack  # type: ignore

        return msgpack.unpackb(data, raw=False)
    if fmt == "json":
        return json.loads(data.decode("utf-8"))
    raise ValueError(f"Unsupported serialization format: {fmt}")


def save_array_npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    return buf.getvalue()


def load_array_npy_bytes(data: bytes) -> np.ndarray:
    buf = io.BytesIO(data)
    return np.load(buf, allow_pickle=False)


@dataclass(frozen=True)
class BundleManifest:
    schema_version: int
    tokenizer_type: str
    params_hash: str
    generation: int
    vocab_size: int
    serialization: str
    params: dict[str, Any]
    decode_meta: dict[str, Any]

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "schema_version": self.schema_version,
                "tokenizer_type": self.tokenizer_type,
                "params_hash": self.params_hash,
                "generation": self.generation,
                "vocab_size": self.vocab_size,
                "serialization": self.serialization,
                "params": self.params,
                "decode_meta": self.decode_meta,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")

    @classmethod
    def from_json(cls, data: bytes) -> "BundleManifest":
        obj = json.loads(data.decode("utf-8"))
        return cls(
            schema_version=int(obj["schema_version"]),
            tokenizer_type=str(obj["tokenizer_type"]),
            params_hash=str(obj["params_hash"]),
            generation=int(obj["generation"]),
            vocab_size=int(obj["vocab_size"]),
            serialization=str(obj.get("serialization", "json")),
            params=dict(obj.get("params", {})),
            decode_meta=dict(obj.get("decode_meta", {})),
        )


def _write_bundle_entry(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    """Write a ZIP entry without timestamps or host-specific metadata.

    Bundle bytes are hashed to form tokenizer/model cache keys, so saving
    the same state must produce the same bytes every time.
    """
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix, so external_attr is interpreted consistently.
    info.external_attr = 0o600 << 16
    zf.writestr(info, data)


def write_portable_bundle(
    path: Path | str,
    manifest: BundleManifest,
    payload_bytes: bytes,
    arrays: Mapping[str, np.ndarray] | None = None,
    cache_entries: Mapping[str, bytes] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wtok_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as zf:
            _write_bundle_entry(zf, "manifest.json", manifest.to_json())
            _write_bundle_entry(
                zf, f"payload.{manifest.serialization}", payload_bytes
            )

            array_index: list[str] = []
            if arrays:
                for name, arr in sorted(arrays.items()):
                    arc_name = f"arrays/{name}.npy"
                    _write_bundle_entry(zf, arc_name, save_array_npy_bytes(arr))
                    array_index.append(arc_name)
            _write_bundle_entry(
                zf,
                "array_index.json",
                json.dumps(array_index, separators=(",", ":")).encode("utf-8"),
            )

            cache_index: list[str] = []
            if cache_entries:
                for key, raw in sorted(cache_entries.items()):
                    arc_name = f"cache/{key}"
                    _write_bundle_entry(zf, arc_name, raw)
                    cache_index.append(arc_name)
            _write_bundle_entry(
                zf,
                "cache_index.json",
                json.dumps(cache_index, separators=(",", ":")).encode("utf-8"),
            )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def read_portable_bundle(
    path: Path | str,
    expected_type: str,
) -> tuple[BundleManifest, Any, dict[str, np.ndarray], dict[str, bytes]]:
    bundle_path = Path(path)
    with zipfile.ZipFile(bundle_path, mode="r") as zf:
        manifest = BundleManifest.from_json(zf.read("manifest.json"))
        if manifest.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema_version={manifest.schema_version}, expected={SCHEMA_VERSION}"
            )
        if manifest.tokenizer_type != expected_type:
            raise ValueError(
                f"Tokenizer type mismatch: bundle={manifest.tokenizer_type}, expected={expected_type}"
            )
        payload_name = f"payload.{manifest.serialization}"
        payload = decode_msgpack_or_json(zf.read(payload_name), manifest.serialization)

        arrays: dict[str, np.ndarray] = {}
        cache_entries: dict[str, bytes] = {}
        for name in zf.namelist():
            if name.startswith("arrays/") and name.endswith(".npy"):
                key = name[len("arrays/") : -4]
                arrays[key] = load_array_npy_bytes(zf.read(name))
            elif name.startswith("cache/"):
                cache_entries[name[len("cache/") :]] = zf.read(name)

    return manifest, payload, arrays, cache_entries


def _build_dct_matrix_np(n: int, dct_type: int, inverse: bool = False) -> np.ndarray:
    """Build orthonormal DCT-I or DCT-II transform matrix of shape (n, n)."""
    if n < 2:
        return np.eye(n, dtype=np.float64)
    if dct_type == 1:
        k = np.arange(n, dtype=np.float64)[:, None]
        idx = np.arange(n, dtype=np.float64)[None, :]
        basis = np.cos(np.pi * k * idx / (n - 1)) * np.sqrt(2.0 / (n - 1))
        if not inverse:
            basis[:, 0] *= 0.5
            basis[:, -1] *= 0.5
            basis[0, :] *= np.sqrt(0.5)
            basis[-1, :] *= np.sqrt(0.5)
        else:
            basis = basis.T
            basis[:, 0] *= np.sqrt(0.5)
            basis[:, -1] *= np.sqrt(0.5)
            basis[0, :] *= np.sqrt(0.5)
            basis[-1, :] *= np.sqrt(0.5)
        return basis
    if dct_type == 2:
        k = np.arange(n, dtype=np.float64)[:, None]
        idx = np.arange(n, dtype=np.float64)[None, :] + 0.5
        basis = np.cos(np.pi * k * idx / n) * np.sqrt(2.0 / n)
        basis[0, :] *= np.sqrt(0.5)
        return basis.T if inverse else basis
    raise ValueError(f"Unsupported DCT type: {dct_type}")


def get_dct_matrix_torch(
    n: int,
    dct_type: int,
    device: str = "cuda",
    dtype: Any = None,
    inverse: bool = False,
) -> Any:
    if not _HAS_TORCH:
        raise RuntimeError("torch is not installed")
    dev = resolve_device(device)
    dt = dtype if dtype is not None else torch.float32
    key = ("inv" if inverse else "fwd", int(n), int(dct_type), dev, str(dt))
    cached = _DCT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    mat_np = _build_dct_matrix_np(n, dct_type, inverse=inverse)
    mat_t = torch.tensor(mat_np, device=dev, dtype=dt)
    _DCT_BASIS_CACHE[key] = mat_t
    return mat_t


def dct_1d_torch(x: Any, dct_type: int, axis: int = -1, device: str = "cuda") -> Any:
    """Apply orthonormal 1D DCT-I/II on a torch.Tensor using cached basis matmul."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, device=resolve_device(device), dtype=torch.float32)
    t_moved = torch.movedim(t, axis, -1)
    n = t_moved.shape[-1]
    if n < 2:
        return t
    mat = get_dct_matrix_torch(n, dct_type, device=str(t_moved.device), dtype=t_moved.dtype, inverse=False)
    out = torch.matmul(t_moved, mat.transpose(0, 1))
    return torch.movedim(out, -1, axis)


def idct_1d_torch(x: Any, dct_type: int, axis: int = -1, device: str = "cuda") -> Any:
    """Apply orthonormal 1D inverse DCT-I/II on a torch.Tensor using cached basis matmul."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, device=resolve_device(device), dtype=torch.float32)
    t_moved = torch.movedim(t, axis, -1)
    n = t_moved.shape[-1]
    if n < 2:
        return t
    mat = get_dct_matrix_torch(n, dct_type, device=str(t_moved.device), dtype=t_moved.dtype, inverse=True)
    out = torch.matmul(t_moved, mat.transpose(0, 1))
    return torch.movedim(out, -1, axis)


def dct_1d(x: np.ndarray, dct_type: int, axis: int = -1) -> np.ndarray:
    try:
        from scipy.fft import dct as _scipy_dct  # type: ignore

        return np.asarray(_scipy_dct(x, type=dct_type, norm="ortho", axis=axis), dtype=np.float64)
    except ImportError:
        arr = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
        n = arr.shape[-1]
        if n < 2:
            return np.moveaxis(arr, -1, axis)
        basis = _build_dct_matrix_np(n, dct_type, inverse=False)
        out = arr @ basis.T
        return np.moveaxis(out, -1, axis)


def idct_1d(x: np.ndarray, dct_type: int, axis: int = -1) -> np.ndarray:
    try:
        from scipy.fft import idct as _scipy_idct  # type: ignore

        return np.asarray(_scipy_idct(x, type=dct_type, norm="ortho", axis=axis), dtype=np.float64)
    except ImportError:
        arr = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
        n = arr.shape[-1]
        if n < 2:
            return np.moveaxis(arr, -1, axis)
        basis = _build_dct_matrix_np(n, dct_type, inverse=True)
        out = arr @ basis.T
        return np.moveaxis(out, -1, axis)


class _Encoder(ABC):
    tokenizer_type: ClassVar[str]

    @abstractmethod
    def fit(self, data: Any) -> None: ...

    @abstractmethod
    def encode(self, data: Any) -> TokenIds: ...

    @abstractmethod
    def getDecoder(self) -> "_Decoder": ...

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @property
    @abstractmethod
    def status(self) -> Mapping[str, Any]: ...

    @abstractmethod
    def save(self, path: Path | str) -> None: ...


class _Decoder(ABC):
    tokenizer_type: ClassVar[str]

    @abstractmethod
    def decode(self, ids: TokenIds) -> Any: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path | str, *, cache_dir: Path | None = None) -> "_Decoder": ...

    @property
    @abstractmethod
    def status(self) -> MappingProxyType[str, Any]: ...


def ensure_1d_ids(ids: Any) -> TokenIds:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D token ID array, got shape {arr.shape}")
    return arr
