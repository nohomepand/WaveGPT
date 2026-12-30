from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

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
    dct_1d,
    dct_1d_torch,
    encode_msgpack_or_json,
    ensure_1d_ids,
    freeze_status,
    idct_1d,
    idct_1d_torch,
    is_cuda_available,
    open_disk_cache,
    read_portable_bundle,
    resolve_device,
    write_portable_bundle,
)

if _HAS_TORCH:
    import torch  # type: ignore


def _to_hwc_float(image: Any) -> np.ndarray:
    if hasattr(image, "mode") and hasattr(image, "convert"):
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[..., None]
    elif arr.ndim == 3 and arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3:
        raise ValueError(f"Expected HxW or HxWxC image, got shape {arr.shape}")
    out = arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        out /= float(np.iinfo(arr.dtype).max)
    elif out.max() > 1.0:
        out = np.clip(out / 255.0, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


class ImageDCT2Encoder(_Encoder):
    """Spatial-frequency image encoder using GPU-accelerated 2D DCT-II when CUDA is available."""

    tokenizer_type: ClassVar[str] = "image_dct2_v4"

    def __init__(
        self,
        patch_size: int = 8,
        levels: int = 256,
        coeff_clip: float = 4.0,
        keep_ratio: float = 1.0,
        device: str = "auto",
        cache_dir: str | Path = "./data/image_encoder_cache",
        disk_write_threshold: int | None = DEFAULT_DISK_WRITE_THRESHOLD,
    ) -> None:
        if patch_size < 2 or patch_size % 2 != 0:
            raise ValueError("patch_size must be an even integer >= 2")
        if levels < 2:
            raise ValueError("levels must be >= 2")
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError("keep_ratio must be in (0.0, 1.0]")
        self.patch_size = int(patch_size)
        self.levels = int(levels)
        self.coeff_clip = float(coeff_clip)
        self.keep_ratio = float(keep_ratio)
        self.keep_bins = max(1, min(self.patch_size, int(round(self.patch_size * self.keep_ratio))))
        self.device = resolve_device(device)

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_write_threshold = disk_write_threshold

        self._cache_temp_dir = tempfile.TemporaryDirectory(
            prefix="image-encoder-",
            dir=str(self.cache_dir),
        )
        self.cache = open_disk_cache(
            self._cache_temp_dir.name,
            disk_write_threshold=self.disk_write_threshold,
        )

        self.generation = 0
        self._fitted = False
        self._scale = np.full((patch_size, patch_size), self.coeff_clip, dtype=np.float64)
        self._scale_t: Any = None
        self._ema_count = 0
        self._last_shape: tuple[int, int, int] | None = None

    def _sync_scale_tensor(self) -> None:
        if self.device.startswith("cuda") and _HAS_TORCH:
            self._scale_t = torch.tensor(self._scale, device=self.device, dtype=torch.float32)

    def _patch_dct2_torch(self, img: np.ndarray) -> Any:
        h, w, c = img.shape
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError("Image height and width must be divisible by patch_size")
        nh, nw = h // self.patch_size, w // self.patch_size
        t = torch.from_numpy(img).to(self.device)
        patches = t.view(nh, self.patch_size, nw, self.patch_size, c).permute(0, 2, 4, 1, 3)
        c1 = dct_1d_torch(patches, dct_type=2, axis=-1, device=self.device)
        return dct_1d_torch(c1, dct_type=2, axis=-2, device=self.device)

    def _patch_dct2_np(self, img: np.ndarray) -> np.ndarray:
        h, w, c = img.shape
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError("Image height and width must be divisible by patch_size")
        nh, nw = h // self.patch_size, w // self.patch_size
        patches = img.reshape(nh, self.patch_size, nw, self.patch_size, c).transpose(0, 2, 4, 1, 3)
        return dct_1d(dct_1d(patches, dct_type=2, axis=-1), dct_type=2, axis=-2)

    def fit(self, data: Any) -> None:
        images = [data] if not isinstance(data, (list, tuple)) else data
        if not images:
            return
        if self.device.startswith("cuda") and _HAS_TORCH:
            with torch.inference_mode():
                max_t = torch.zeros((self.patch_size, self.patch_size), device=self.device, dtype=torch.float32)
                for item in images:
                    img = _to_hwc_float(item)
                    coeffs = self._patch_dct2_torch(img)
                    max_t = torch.maximum(max_t, coeffs.abs().amax(dim=(0, 1, 2)))
                max_vals = np.maximum(max_t.cpu().numpy().astype(np.float64), 1e-2)
        else:
            max_vals = np.zeros((self.patch_size, self.patch_size), dtype=np.float64)
            for item in images:
                img = _to_hwc_float(item)
                coeffs = self._patch_dct2_np(img)
                max_vals = np.maximum(max_vals, np.max(np.abs(coeffs), axis=(0, 1, 2)))
            max_vals = np.maximum(max_vals, 1e-2)

        alpha = 0.25 if self._ema_count > 0 else 1.0
        self._scale = (1.0 - alpha) * self._scale + alpha * max_vals
        self._sync_scale_tensor()
        self._ema_count += 1
        self._fitted = True
        self.generation += 1
        self.cache.set(f"scale:{self.generation}", self._scale.tobytes())
        self.cache.set("meta:generation", self.generation)

    def encode(self, data: Any) -> TokenIds:
        img = _to_hwc_float(data)
        h, w, c = img.shape
        self._last_shape = (h, w, c)
        if self.device.startswith("cuda") and _HAS_TORCH:
            if self._scale_t is None:
                self._sync_scale_tensor()
            with torch.inference_mode():
                coeffs = self._patch_dct2_torch(img)
                kept = coeffs[:, :, :, : self.keep_bins, : self.keep_bins]
                scale_kept = self._scale_t[: self.keep_bins, : self.keep_bins].view(
                    1, 1, 1, self.keep_bins, self.keep_bins
                )
                normed = torch.clamp(kept / scale_kept, -1.0, 1.0)
                q = torch.round((normed + 1.0) * 0.5 * float(self.levels - 1)).to(torch.int64)
                return q.reshape(-1).cpu().numpy()

        coeffs = self._patch_dct2_np(img)
        kept = coeffs[:, :, :, : self.keep_bins, : self.keep_bins]
        scale_kept = self._scale[: self.keep_bins, : self.keep_bins]
        normed = np.clip(kept / scale_kept[None, None, None, :, :], -1.0, 1.0)
        q = np.rint((normed + 1.0) * 0.5 * (self.levels - 1)).astype(np.int64)
        return q.reshape(-1)

    def getDecoder(self) -> "ImageDCT2Decoder":
        params = {
            "patch_size": self.patch_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "levels": self.levels,
            "coeff_clip": self.coeff_clip,
        }
        decode_meta = {
            "fitted": self._fitted,
            "patch_size": self.patch_size,
            "keep_bins": self.keep_bins,
            "levels": self.levels,
            "last_shape": list(self._last_shape) if self._last_shape else None,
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
        return ImageDCT2Decoder(
            manifest=manifest,
            scale=self._scale,
            fitted=self._fitted,
            device=self.device,
        )

    @property
    def vocab_size(self) -> int:
        return self.levels

    @property
    def status(self) -> Mapping[str, Any]:
        return {
            "tokenizer_type": self.tokenizer_type,
            "fitted": self._fitted,
            "generation": self.generation,
            "vocab_size": self.vocab_size,
            "patch_size": self.patch_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "dct_type": 2,
            "device": self.device,
            "cuda_available": is_cuda_available(),
            "ema_updates": self._ema_count,
            "memory_budget_bytes": MAX_MEMORY_BUDGET_BYTES,
            "disk_write_threshold": self.disk_write_threshold,
        }

    def save(self, path: Path | str) -> None:
        params = {
            "patch_size": self.patch_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "levels": self.levels,
            "coeff_clip": self.coeff_clip,
        }
        decode_meta = {
            "fitted": self._fitted,
            "patch_size": self.patch_size,
            "keep_bins": self.keep_bins,
            "levels": self.levels,
            "last_shape": list(self._last_shape) if self._last_shape else None,
        }
        payload_bytes, fmt = encode_msgpack_or_json(
            {"fitted": self._fitted, "decode_meta": decode_meta}
        )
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
        write_portable_bundle(path, manifest, payload_bytes, arrays={"scale": self._scale})

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            self._cache_temp_dir.cleanup()

    def __enter__(self) -> "ImageDCT2Encoder":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class ImageDCT2Decoder(_Decoder):
    tokenizer_type: ClassVar[str] = "image_dct2_v4"

    def __init__(
        self,
        manifest: BundleManifest,
        scale: np.ndarray,
        *,
        fitted: bool = True,
        device: str = "auto",
    ) -> None:
        self._manifest = manifest
        self._scale = np.array(scale, dtype=np.float64, copy=True)
        self._fitted = bool(fitted)
        self.device = resolve_device(device)
        self._scale_t: Any = (
            torch.tensor(self._scale, device=self.device, dtype=torch.float32)
            if self.device.startswith("cuda") and _HAS_TORCH
            else None
        )
        self._status = freeze_status(
            {
                "tokenizer_type": manifest.tokenizer_type,
                "params_hash": manifest.params_hash,
                "generation": manifest.generation,
                "vocab_size": manifest.vocab_size,
                "serialization": manifest.serialization,
                "patch_size": int(manifest.params["patch_size"]),
                "keep_bins": int(manifest.params["keep_bins"]),
                "dct_type": 2,
                "device": self.device,
                "cuda_available": is_cuda_available(),
                "fitted": self._fitted,
                "hydrated_in_memory": True,
            }
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        cache_dir: Path | None = None,
        device: str = "auto",
    ) -> "ImageDCT2Decoder":
        manifest, payload, arrays, _ = read_portable_bundle(path, cls.tokenizer_type)
        fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        return cls(manifest=manifest, scale=arrays["scale"], fitted=fitted, device=device)

    def decode(self, ids: TokenIds) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Cannot decode from an unfitted ImageDCT2Encoder bundle")
        arr = ensure_1d_ids(ids)
        last_shape = self._manifest.decode_meta.get("last_shape")
        if not last_shape or len(last_shape) != 3:
            raise ValueError("Bundle is missing last_shape metadata for image decoding")
        h, w, c = map(int, last_shape)
        p = int(self._manifest.params["patch_size"])
        kb = int(self._manifest.params["keep_bins"])
        levels = int(self._manifest.params["levels"])
        nh, nw = h // p, w // p
        expected = nh * nw * c * kb * kb
        if arr.size != expected:
            raise ValueError(f"Token length {arr.size} != expected {expected}")

        if self.device.startswith("cuda") and _HAS_TORCH and self._scale_t is not None:
            with torch.inference_mode():
                q = torch.from_numpy(arr.reshape(nh, nw, c, kb, kb)).to(self.device)
                q = torch.clamp(q, 0, levels - 1).to(torch.float32)
                normed = (q / float(levels - 1)) * 2.0 - 1.0
                coeffs = torch.zeros((nh, nw, c, p, p), device=self.device, dtype=torch.float32)
                coeffs[:, :, :, :kb, :kb] = normed * self._scale_t[:kb, :kb].view(1, 1, 1, kb, kb)
                patches = idct_1d_torch(
                    idct_1d_torch(coeffs, dct_type=2, axis=-1, device=self.device),
                    dct_type=2,
                    axis=-2,
                    device=self.device,
                )
                img = patches.permute(0, 3, 1, 4, 2).reshape(h, w, c)
                return torch.clamp(img, 0.0, 1.0).cpu().numpy().astype(np.float64)

        q = np.clip(arr, 0, levels - 1).reshape(nh, nw, c, kb, kb)
        normed = (q.astype(np.float64) / (levels - 1)) * 2.0 - 1.0
        coeffs = np.zeros((nh, nw, c, p, p), dtype=np.float64)
        coeffs[:, :, :, :kb, :kb] = normed * self._scale[:kb, :kb][None, None, None, :, :]
        patches = idct_1d(idct_1d(coeffs, dct_type=2, axis=-1), dct_type=2, axis=-2)
        img = patches.transpose(0, 3, 1, 4, 2).reshape(h, w, c)
        return np.clip(img, 0.0, 1.0)

    @property
    def status(self) -> MappingProxyType[str, Any]:
        return self._status
