from __future__ import annotations

from collections.abc import Mapping
import io
import math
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


def _load_pil_image(image: Any):
    """Return a Pillow image for PIL/path/bytes input, otherwise None."""
    if hasattr(image, "mode") and hasattr(image, "convert"):
        return image.copy()
    if isinstance(image, (str, Path, bytes, bytearray, memoryview)):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required to encode image paths or bytes"
            ) from exc
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                return opened.copy()
        with Image.open(io.BytesIO(bytes(image))) as opened:
            return opened.copy()
    return None


def _to_hwc_float(
    image: Any, color_mode: str | None = None
) -> tuple[np.ndarray, str]:
    pil_image = _load_pil_image(image)
    if pil_image is not None:
        mode = color_mode or (
            pil_image.mode if pil_image.mode in ("L", "RGB", "RGBA") else "RGB"
        )
        converted = pil_image.convert(mode)
        arr = np.asarray(converted, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[..., None]
        return np.clip(arr, 0.0, 1.0), mode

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
    elif out.size and out.max() > 1.0:
        out = np.clip(out / 255.0, 0.0, 1.0)
    out = np.clip(out, 0.0, 1.0)

    channels = out.shape[-1]
    mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(channels, "RGB")
    if color_mode is not None and color_mode != mode:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Pillow is required to convert image color modes"
            ) from exc
        uint8 = np.rint(out * 255.0).astype(np.uint8)
        if channels == 1:
            uint8 = uint8[..., 0]
        converted = Image.fromarray(uint8, mode=mode).convert(color_mode)
        out = np.asarray(converted, dtype=np.float32) / 255.0
        if out.ndim == 2:
            out = out[..., None]
        mode = color_mode
    return out, mode


def _padded_length(length: int, patch_size: int, stride: int) -> int:
    if length <= patch_size:
        return patch_size
    steps = math.ceil((length - patch_size) / stride)
    return patch_size + steps * stride


def _patch_grid(
    height: int, width: int, patch_size: int, stride: int
) -> tuple[int, int, int, int]:
    padded_h = _padded_length(height, patch_size, stride)
    padded_w = _padded_length(width, patch_size, stride)
    return (
        (padded_h - patch_size) // stride + 1,
        (padded_w - patch_size) // stride + 1,
        padded_h,
        padded_w,
    )


def _pad_hwc_np(
    img: np.ndarray, padded_h: int, padded_w: int
) -> np.ndarray:
    pad_h = padded_h - img.shape[0]
    pad_w = padded_w - img.shape[1]
    if pad_h == 0 and pad_w == 0:
        return img
    mode = (
        "reflect"
        if img.shape[0] > 1 and img.shape[1] > 1
        else "edge"
    )
    return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)


def _overlap_window(patch_size: int, stride: int) -> np.ndarray:
    if stride >= patch_size:
        return np.ones((patch_size, patch_size), dtype=np.float64)
    # Positive raised-cosine window.  With stride=patch_size/2, overlap-add
    # is smooth while avoiding the zero endpoints of a conventional Hann
    # window, which would make edge reconstruction ill-conditioned.
    positions = np.arange(patch_size, dtype=np.float64) + 0.5
    window_1d = np.sin(np.pi * positions / patch_size) ** 2
    return np.outer(window_1d, window_1d)


class ImageDCT2Encoder(_Encoder):
    """Spatial-frequency image encoder using 2D DCT-II patches.

    ``stride=patch_size`` gives ordinary non-overlapping blocks.
    ``stride=patch_size // 2`` slides by half a block in both directions,
    producing roughly four times as many patch tokens but reducing block
    boundary artifacts through overlap-add decoding.  Images whose size is
    not divisible by the patch/stride grid are reflect-padded for encoding
    and cropped back to their original size when decoded.
    """

    tokenizer_type: ClassVar[str] = "image_dct2_v5"

    def __init__(
        self,
        patch_size: int = 8,
        levels: int = 256,
        coeff_clip: float = 4.0,
        keep_ratio: float = 1.0,
        stride: int | None = None,
        color_mode: str | None = None,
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
        if stride is not None and not (1 <= int(stride) <= patch_size):
            raise ValueError("stride must be between 1 and patch_size")
        if color_mode not in (None, "L", "RGB", "RGBA"):
            raise ValueError("color_mode must be None, 'L', 'RGB', or 'RGBA'")
        self.patch_size = int(patch_size)
        self.stride = self.patch_size if stride is None else int(stride)
        self.color_mode = color_mode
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
        self._last_mode: str | None = None

    def _sync_scale_tensor(self) -> None:
        if self.device.startswith("cuda") and _HAS_TORCH:
            self._scale_t = torch.tensor(self._scale, device=self.device, dtype=torch.float32)

    def _patch_dct2_torch(self, img: np.ndarray) -> Any:
        h, w, c = img.shape
        nh, nw, padded_h, padded_w = _patch_grid(
            h, w, self.patch_size, self.stride
        )
        padded = _pad_hwc_np(img, padded_h, padded_w)
        t = torch.from_numpy(padded).to(self.device)
        # NCHW -> unfold -> (patch_y, patch_x, channel, patch_h, patch_w)
        unfolded = torch.nn.functional.unfold(
            t.permute(2, 0, 1).unsqueeze(0),
            kernel_size=self.patch_size,
            stride=self.stride,
        )
        patches = unfolded.reshape(
            c, self.patch_size, self.patch_size, nh, nw
        ).permute(3, 4, 0, 1, 2)
        c1 = dct_1d_torch(patches, dct_type=2, axis=-1, device=self.device)
        return dct_1d_torch(c1, dct_type=2, axis=-2, device=self.device)

    def _patch_dct2_np(self, img: np.ndarray) -> np.ndarray:
        h, w, c = img.shape
        nh, nw, padded_h, padded_w = _patch_grid(
            h, w, self.patch_size, self.stride
        )
        padded = _pad_hwc_np(img, padded_h, padded_w)
        y_starts = np.arange(nh) * self.stride
        x_starts = np.arange(nw) * self.stride
        offsets = np.arange(self.patch_size)
        patches = padded[
            y_starts[:, None, None, None] + offsets[None, None, :, None],
            x_starts[None, :, None, None] + offsets[None, None, None, :],
            :,
        ]
        # (nh, nw, patch_h, patch_w, c) -> (nh, nw, c, patch_h, patch_w)
        patches = patches.transpose(0, 1, 4, 2, 3)
        return dct_1d(dct_1d(patches, dct_type=2, axis=-1), dct_type=2, axis=-2)

    def fit(self, data: Any) -> None:
        images = [data] if not isinstance(data, (list, tuple)) else data
        if not images:
            return
        if self.device.startswith("cuda") and _HAS_TORCH:
            with torch.inference_mode():
                max_t = torch.zeros((self.patch_size, self.patch_size), device=self.device, dtype=torch.float32)
                for item in images:
                    img, _mode = _to_hwc_float(item, self.color_mode)
                    coeffs = self._patch_dct2_torch(img)
                    max_t = torch.maximum(max_t, coeffs.abs().amax(dim=(0, 1, 2)))
                max_vals = np.maximum(max_t.cpu().numpy().astype(np.float64), 1e-2)
        else:
            max_vals = np.zeros((self.patch_size, self.patch_size), dtype=np.float64)
            for item in images:
                img, _mode = _to_hwc_float(item, self.color_mode)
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
        img, mode = _to_hwc_float(data, self.color_mode)
        h, w, c = img.shape
        self._last_shape = (h, w, c)
        self._last_mode = mode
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

    def encode_file(self, path: str | Path) -> TokenIds:
        """Encode an image file readable by Pillow (PNG, JPEG, WebP, ...)."""
        return self.encode(Path(path))

    def encode_bytes(self, data: bytes | bytearray | memoryview) -> TokenIds:
        """Encode encoded image bytes readable by Pillow."""
        return self.encode(bytes(data))

    def _params(self) -> dict[str, Any]:
        return {
            "patch_size": self.patch_size,
            "stride": self.stride,
            "color_mode": self.color_mode,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "levels": self.levels,
            "coeff_clip": self.coeff_clip,
        }

    def _decode_meta(self) -> dict[str, Any]:
        return {
            "fitted": self._fitted,
            "patch_size": self.patch_size,
            "stride": self.stride,
            "keep_bins": self.keep_bins,
            "levels": self.levels,
            "last_shape": list(self._last_shape) if self._last_shape else None,
            "last_mode": self._last_mode,
        }

    def getDecoder(self) -> "ImageDCT2Decoder":
        params = self._params()
        decode_meta = self._decode_meta()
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
            "stride": self.stride,
            "color_mode": self.color_mode,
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
        params = self._params()
        decode_meta = self._decode_meta()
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
    tokenizer_type: ClassVar[str] = "image_dct2_v5"
    _legacy_tokenizer_type: ClassVar[str] = "image_dct2_v4"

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
                "stride": int(
                    manifest.params.get("stride", manifest.params["patch_size"])
                ),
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
        try:
            manifest, payload, arrays, _ = read_portable_bundle(
                path, cls.tokenizer_type
            )
        except ValueError:
            # v4 bundles used non-overlapping patches and had no stride.
            manifest, payload, arrays, _ = read_portable_bundle(
                path, cls._legacy_tokenizer_type
            )
        fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        return cls(manifest=manifest, scale=arrays["scale"], fitted=fitted, device=device)

    def decode(
        self,
        ids: TokenIds,
        shape: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        """Decode tokens to an HxWxC float array in [0, 1].

        Overlapping patches are combined by weighted overlap-add and the
        result is cropped from the padded grid to the original shape.
        """
        if not self._fitted:
            raise RuntimeError("Cannot decode from an unfitted ImageDCT2Encoder bundle")
        arr = ensure_1d_ids(ids)
        last_shape = shape or self._manifest.decode_meta.get("last_shape")
        if not last_shape or len(last_shape) != 3:
            raise ValueError("Bundle is missing last_shape metadata for image decoding")
        h, w, c = map(int, last_shape)
        p = int(self._manifest.params["patch_size"])
        stride = int(self._manifest.params.get("stride", p))
        kb = int(self._manifest.params["keep_bins"])
        levels = int(self._manifest.params["levels"])
        nh, nw, padded_h, padded_w = _patch_grid(h, w, p, stride)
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
                patches_np = patches.cpu().numpy().astype(np.float64)
        else:
            q = np.clip(arr, 0, levels - 1).reshape(nh, nw, c, kb, kb)
            normed = (q.astype(np.float64) / (levels - 1)) * 2.0 - 1.0
            coeffs = np.zeros((nh, nw, c, p, p), dtype=np.float64)
            coeffs[:, :, :, :kb, :kb] = normed * self._scale[:kb, :kb][None, None, None, :, :]
            patches_np = idct_1d(
                idct_1d(coeffs, dct_type=2, axis=-1), dct_type=2, axis=-2
            )

        window = _overlap_window(p, stride)
        accum = np.zeros((padded_h, padded_w, c), dtype=np.float64)
        weights = np.zeros((padded_h, padded_w, 1), dtype=np.float64)
        for iy in range(nh):
            y = iy * stride
            for ix in range(nw):
                x = ix * stride
                patch = patches_np[iy, ix].transpose(1, 2, 0)
                accum[y:y + p, x:x + p] += patch * window[:, :, None]
                weights[y:y + p, x:x + p] += window[:, :, None]
        img = accum / np.maximum(weights, 1e-12)
        return np.clip(img[:h, :w], 0.0, 1.0)

    def decode_pil(
        self,
        ids: TokenIds,
        shape: tuple[int, int, int] | None = None,
    ):
        """Decode tokens directly to a Pillow image."""
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required for decode_pil()") from exc
        img = self.decode(ids, shape=shape)
        uint8 = np.rint(img * 255.0).astype(np.uint8)
        channels = uint8.shape[-1]
        mode = self._manifest.decode_meta.get("last_mode") or {
            1: "L",
            3: "RGB",
            4: "RGBA",
        }.get(channels, "RGB")
        if channels == 1:
            uint8 = uint8[..., 0]
        return Image.fromarray(uint8, mode=mode)

    def save_image(
        self,
        ids: TokenIds,
        path: str | Path,
        *,
        shape: tuple[int, int, int] | None = None,
        format: str | None = None,
    ) -> None:
        """Decode tokens and save them through Pillow."""
        self.decode_pil(ids, shape=shape).save(path, format=format)

    @property
    def status(self) -> MappingProxyType[str, Any]:
        return self._status


def _extract_patches_np(
    img: np.ndarray, patch_size: int, stride: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract overlapping HWC patches as (grid_y, grid_x, patch, patch, C)."""
    h, w, _c = img.shape
    nh, nw, padded_h, padded_w = _patch_grid(h, w, patch_size, stride)
    padded = _pad_hwc_np(img, padded_h, padded_w)
    y_starts = np.arange(nh) * stride
    x_starts = np.arange(nw) * stride
    offsets = np.arange(patch_size)
    patches = padded[
        y_starts[:, None, None, None] + offsets[None, None, :, None],
        x_starts[None, :, None, None] + offsets[None, None, None, :],
        :,
    ]
    return patches, (nh, nw, padded_h, padded_w)


def _overlap_add_patches(
    patches: np.ndarray,
    shape: tuple[int, int, int],
    patch_size: int,
    stride: int,
) -> np.ndarray:
    """Combine (grid_y, grid_x, patch, patch, C) patches into an image."""
    h, w, c = shape
    nh, nw, padded_h, padded_w = _patch_grid(h, w, patch_size, stride)
    if patches.shape != (nh, nw, patch_size, patch_size, c):
        raise ValueError(
            f"Patch grid {patches.shape} does not match image shape {shape}"
        )
    window = _overlap_window(patch_size, stride)
    accum = np.zeros((padded_h, padded_w, c), dtype=np.float64)
    weights = np.zeros((padded_h, padded_w, 1), dtype=np.float64)
    for iy in range(nh):
        y = iy * stride
        for ix in range(nw):
            x = ix * stride
            accum[y : y + patch_size, x : x + patch_size] += (
                patches[iy, ix] * window[:, :, None]
            )
            weights[y : y + patch_size, x : x + patch_size] += window[:, :, None]
    img = accum / np.maximum(weights, 1e-12)
    return np.clip(img[:h, :w], 0.0, 1.0)


def _nearest_codebook_ids(vectors: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    ids = np.empty(vectors.shape[0], dtype=np.int64)
    codebook_norm = np.sum(codebook * codebook, axis=1)
    for start in range(0, vectors.shape[0], 1024):
        chunk = vectors[start : start + 1024]
        distances = (
            np.sum(chunk * chunk, axis=1)[:, None]
            - 2.0 * chunk @ codebook.T
            + codebook_norm[None, :]
        )
        ids[start : start + chunk.shape[0]] = np.argmin(distances, axis=1)
    return ids


def _fit_codebook(
    vectors: np.ndarray,
    vocab_size: int,
    *,
    iterations: int,
    seed: int,
) -> np.ndarray:
    """Fit a small deterministic k-means codebook."""
    rng = np.random.default_rng(seed)
    effective_vocab = min(int(vocab_size), vectors.shape[0])
    initial = rng.choice(vectors.shape[0], size=effective_vocab, replace=False)
    codebook = vectors[initial].astype(np.float64, copy=True)
    for _ in range(max(1, iterations)):
        ids = _nearest_codebook_ids(vectors, codebook)
        updated = codebook.copy()
        for code in range(effective_vocab):
            members = vectors[ids == code]
            if members.shape[0]:
                updated[code] = members.mean(axis=0)
            else:
                # Re-seed an empty cluster at a poorly represented vector.
                errors = np.sum((vectors - codebook[ids]) ** 2, axis=1)
                updated[code] = vectors[int(np.argmax(errors))]
        if np.allclose(updated, codebook, rtol=0.0, atol=1e-10):
            codebook = updated
            break
        codebook = updated
    return codebook


class ImageConvPatchifyEncoder(_Encoder):
    """Convolutional patchify image tokenizer with one token per cell.

    A ``patch_size`` receptive field slides by ``stride`` pixels (half the
    patch by default).  Each overlapping patch is projected by a learned
    linear map -- mathematically a strided convolution -- into
    ``latent_dim`` dimensions, then vector-quantized to one codebook ID.
    Thus a cell emits exactly one discrete token, unlike the DCT tokenizer
    above, which emits one token per retained coefficient.

    ``fit`` learns the projection with PCA and the codebook with k-means.
    This is a deterministic, trainable-parameter-free starting point; the
    same interface can later be backed by a learned VQ-VAE encoder/decoder.
    ``encode_vectors`` exposes the continuous pre-quantization cell vectors
    for models that consume embeddings directly.
    """

    tokenizer_type: ClassVar[str] = "image_conv_patchify_v1"

    def __init__(
        self,
        patch_size: int = 16,
        stride: int | None = None,
        latent_dim: int = 64,
        vocab_size: int = 4096,
        color_mode: str | None = "RGB",
        max_fit_patches: int = 20000,
        kmeans_iterations: int = 25,
        seed: int = 0,
    ) -> None:
        if patch_size < 2 or patch_size % 2 != 0:
            raise ValueError("patch_size must be an even integer >= 2")
        if stride is not None and not (1 <= int(stride) <= patch_size):
            raise ValueError("stride must be between 1 and patch_size")
        if latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if color_mode not in (None, "L", "RGB", "RGBA"):
            raise ValueError("color_mode must be None, 'L', 'RGB', or 'RGBA'")
        self.patch_size = int(patch_size)
        self.stride = self.patch_size // 2 if stride is None else int(stride)
        self.latent_dim = int(latent_dim)
        self.requested_vocab_size = int(vocab_size)
        self.color_mode = color_mode
        self.max_fit_patches = int(max_fit_patches)
        self.kmeans_iterations = int(kmeans_iterations)
        self.seed = int(seed)
        self.generation = 0
        self._fitted = False
        self._channels: int | None = None
        self._mean: np.ndarray | None = None
        self._components: np.ndarray | None = None
        self._codebook: np.ndarray | None = None
        self._last_shape: tuple[int, int, int] | None = None
        self._last_mode: str | None = None

    def _images(self, data: Any) -> list[Any]:
        if isinstance(data, (list, tuple)):
            return list(data)
        return [data]

    def fit(self, data: Any) -> None:
        patch_rows: list[np.ndarray] = []
        channels: int | None = None
        for item in self._images(data):
            img, _mode = _to_hwc_float(item, self.color_mode)
            if channels is None:
                channels = img.shape[-1]
            elif img.shape[-1] != channels:
                raise ValueError("All fit images must have the same channel count")
            patches, _grid = _extract_patches_np(
                img, self.patch_size, self.stride
            )
            patch_rows.append(patches.reshape(-1, self.patch_size**2 * channels))
        if not patch_rows or channels is None:
            raise ValueError("fit requires at least one image")

        vectors = np.concatenate(patch_rows, axis=0).astype(np.float64)
        rng = np.random.default_rng(self.seed)
        if vectors.shape[0] > self.max_fit_patches:
            chosen = rng.choice(
                vectors.shape[0], size=self.max_fit_patches, replace=False
            )
            vectors = vectors[np.sort(chosen)]

        self._channels = channels
        self._mean = vectors.mean(axis=0)
        centered = vectors - self._mean
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        components = np.zeros((self.latent_dim, vectors.shape[1]), dtype=np.float64)
        usable = min(self.latent_dim, vt.shape[0])
        components[:usable] = vt[:usable]
        self._components = components
        latent = centered @ components.T
        self._codebook = _fit_codebook(
            latent,
            self.requested_vocab_size,
            iterations=self.kmeans_iterations,
            seed=self.seed,
        )
        self._fitted = True
        self.generation += 1

    def encode_vectors(self, data: Any) -> np.ndarray:
        """Return continuous cell vectors with shape (grid_y, grid_x, latent)."""
        if not self._fitted or self._mean is None or self._components is None:
            raise RuntimeError("ImageConvPatchifyEncoder must be fitted before encoding")
        img, mode = _to_hwc_float(data, self.color_mode)
        if img.shape[-1] != self._channels:
            raise ValueError(
                f"Expected {self._channels} channels, got {img.shape[-1]}"
            )
        self._last_shape = tuple(img.shape)  # type: ignore[assignment]
        self._last_mode = mode
        patches, (nh, nw, _ph, _pw) = _extract_patches_np(
            img, self.patch_size, self.stride
        )
        rows = patches.reshape(nh * nw, -1).astype(np.float64)
        latent = (rows - self._mean) @ self._components.T
        return latent.reshape(nh, nw, self.latent_dim)

    def encode(self, data: Any) -> TokenIds:
        """Encode an image to one discrete token ID per patchify cell."""
        if self._codebook is None:
            raise RuntimeError("ImageConvPatchifyEncoder must be fitted before encoding")
        vectors = self.encode_vectors(data)
        return _nearest_codebook_ids(
            vectors.reshape(-1, self.latent_dim), self._codebook
        )

    def encode_file(self, path: str | Path) -> TokenIds:
        return self.encode(Path(path))

    def encode_bytes(self, data: bytes | bytearray | memoryview) -> TokenIds:
        return self.encode(bytes(data))

    def _params(self) -> dict[str, Any]:
        return {
            "patch_size": self.patch_size,
            "stride": self.stride,
            "latent_dim": self.latent_dim,
            "vocab_size": self.vocab_size,
            "requested_vocab_size": self.requested_vocab_size,
            "color_mode": self.color_mode,
            "channels": self._channels,
        }

    def _decode_meta(self) -> dict[str, Any]:
        return {
            "fitted": self._fitted,
            "last_shape": list(self._last_shape) if self._last_shape else None,
            "last_mode": self._last_mode,
        }

    def getDecoder(self) -> "ImageConvPatchifyDecoder":
        if not self._fitted:
            raise RuntimeError("Cannot get a decoder before fit")
        params = self._params()
        manifest = BundleManifest(
            schema_version=SCHEMA_VERSION,
            tokenizer_type=self.tokenizer_type,
            params_hash=canonical_params_hash(params),
            generation=self.generation,
            vocab_size=self.vocab_size,
            serialization="json",
            params=params,
            decode_meta=self._decode_meta(),
        )
        return ImageConvPatchifyDecoder(
            manifest=manifest,
            mean=self._mean,
            components=self._components,
            codebook=self._codebook,
            fitted=self._fitted,
        )

    @property
    def vocab_size(self) -> int:
        if self._codebook is not None:
            return int(self._codebook.shape[0])
        return self.requested_vocab_size

    @property
    def status(self) -> Mapping[str, Any]:
        return {
            "tokenizer_type": self.tokenizer_type,
            "fitted": self._fitted,
            "generation": self.generation,
            "vocab_size": self.vocab_size,
            "patch_size": self.patch_size,
            "stride": self.stride,
            "latent_dim": self.latent_dim,
            "color_mode": self.color_mode,
            "channels": self._channels,
        }

    def save(self, path: Path | str) -> None:
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted ImageConvPatchifyEncoder")
        params = self._params()
        decode_meta = self._decode_meta()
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
        write_portable_bundle(
            path,
            manifest,
            payload_bytes,
            arrays={
                "mean": self._mean,
                "components": self._components,
                "codebook": self._codebook,
            },
        )


class ImageConvPatchifyDecoder(_Decoder):
    tokenizer_type: ClassVar[str] = "image_conv_patchify_v1"

    def __init__(
        self,
        manifest: BundleManifest,
        mean: np.ndarray,
        components: np.ndarray,
        codebook: np.ndarray,
        *,
        fitted: bool = True,
    ) -> None:
        self._manifest = manifest
        self._mean = np.array(mean, dtype=np.float64, copy=True)
        self._components = np.array(components, dtype=np.float64, copy=True)
        self._codebook = np.array(codebook, dtype=np.float64, copy=True)
        self._fitted = bool(fitted)
        self._status = freeze_status(
            {
                "tokenizer_type": manifest.tokenizer_type,
                "params_hash": manifest.params_hash,
                "generation": manifest.generation,
                "vocab_size": manifest.vocab_size,
                "serialization": manifest.serialization,
                "patch_size": int(manifest.params["patch_size"]),
                "stride": int(manifest.params["stride"]),
                "latent_dim": int(manifest.params["latent_dim"]),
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
    ) -> "ImageConvPatchifyDecoder":
        manifest, payload, arrays, _ = read_portable_bundle(path, cls.tokenizer_type)
        fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        return cls(
            manifest=manifest,
            mean=arrays["mean"],
            components=arrays["components"],
            codebook=arrays["codebook"],
            fitted=fitted,
        )

    def decode_vectors(
        self,
        vectors: np.ndarray,
        shape: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        """Decode continuous (grid_y, grid_x, latent) cell vectors."""
        if not self._fitted:
            raise RuntimeError("Cannot decode from an unfitted patchify bundle")
        last_shape = shape or self._manifest.decode_meta.get("last_shape")
        if not last_shape or len(last_shape) != 3:
            raise ValueError("Bundle is missing last_shape metadata for image decoding")
        h, w, c = map(int, last_shape)
        p = int(self._manifest.params["patch_size"])
        stride = int(self._manifest.params["stride"])
        latent_dim = int(self._manifest.params["latent_dim"])
        nh, nw, _ph, _pw = _patch_grid(h, w, p, stride)
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.shape != (nh, nw, latent_dim):
            raise ValueError(
                f"Vector grid {arr.shape} != expected {(nh, nw, latent_dim)}"
            )
        rows = self._mean + arr.reshape(nh * nw, latent_dim) @ self._components
        patches = rows.reshape(nh, nw, p, p, c)
        return _overlap_add_patches(patches, (h, w, c), p, stride)

    def decode(
        self,
        ids: TokenIds,
        shape: tuple[int, int, int] | None = None,
    ) -> np.ndarray:
        """Decode one token ID per cell to an HxWxC float array."""
        arr = ensure_1d_ids(ids)
        last_shape = shape or self._manifest.decode_meta.get("last_shape")
        if not last_shape or len(last_shape) != 3:
            raise ValueError("Bundle is missing last_shape metadata for image decoding")
        h, w, c = map(int, last_shape)
        p = int(self._manifest.params["patch_size"])
        stride = int(self._manifest.params["stride"])
        nh, nw, _ph, _pw = _patch_grid(h, w, p, stride)
        if arr.size != nh * nw:
            raise ValueError(f"Token length {arr.size} != expected {nh * nw}")
        clipped = np.clip(arr, 0, self._codebook.shape[0] - 1)
        vectors = self._codebook[clipped].reshape(
            nh, nw, int(self._manifest.params["latent_dim"])
        )
        return self.decode_vectors(vectors, shape=(h, w, c))

    def decode_pil(
        self,
        ids: TokenIds,
        shape: tuple[int, int, int] | None = None,
    ):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required for decode_pil()") from exc
        img = self.decode(ids, shape=shape)
        uint8 = np.rint(img * 255.0).astype(np.uint8)
        channels = uint8.shape[-1]
        mode = self._manifest.decode_meta.get("last_mode") or {
            1: "L",
            3: "RGB",
            4: "RGBA",
        }.get(channels, "RGB")
        if channels == 1:
            uint8 = uint8[..., 0]
        return Image.fromarray(uint8, mode=mode)

    def save_image(
        self,
        ids: TokenIds,
        path: str | Path,
        *,
        shape: tuple[int, int, int] | None = None,
        format: str | None = None,
    ) -> None:
        self.decode_pil(ids, shape=shape).save(path, format=format)

    @property
    def status(self) -> MappingProxyType[str, Any]:
        return self._status
