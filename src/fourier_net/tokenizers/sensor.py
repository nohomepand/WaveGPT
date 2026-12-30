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


class SensorDCT1Encoder(_Encoder):
    """Time-frequency multi-channel sensor encoder using GPU-fused DCT-I + quantization when CUDA is available."""

    tokenizer_type: ClassVar[str] = "sensor_dct1_v4"

    def __init__(
        self,
        window_size: int = 128,
        channels: int = 1,
        levels: int = 256,
        coeff_clip: float = 8.0,
        keep_ratio: float = 1.0,
        device: str = "auto",
        cuda_batch_windows: int = 4096,
        cache_dir: str | Path = "./data/sensor_encoder_cache",
        disk_write_threshold: int | None = DEFAULT_DISK_WRITE_THRESHOLD,
    ) -> None:
        if window_size < 4:
            raise ValueError("window_size must be >= 4 for DCT-I")
        if channels < 1:
            raise ValueError("channels must be >= 1")
        if levels < 2:
            raise ValueError("levels must be >= 2")
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError("keep_ratio must be in (0.0, 1.0]")
        self.window_size = int(window_size)
        self.channels = int(channels)
        self.levels = int(levels)
        self.coeff_clip = float(coeff_clip)
        self.keep_ratio = float(keep_ratio)
        self.keep_bins = max(1, min(self.window_size, int(round(self.window_size * self.keep_ratio))))
        self.device = resolve_device(device)
        self.cuda_batch_windows = max(1, int(cuda_batch_windows))

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_write_threshold = disk_write_threshold

        self._cache_temp_dir = tempfile.TemporaryDirectory(
            prefix="sensor-encoder-",
            dir=str(self.cache_dir),
        )
        self.cache = open_disk_cache(
            self._cache_temp_dir.name,
            disk_write_threshold=self.disk_write_threshold,
        )

        self.generation = 0
        self._fitted = False
        self._mean = np.zeros((self.channels,), dtype=np.float64)
        self._scale = np.full((self.channels, self.window_size), self.coeff_clip, dtype=np.float64)
        self._mean_t: Any = None
        self._scale_t: Any = None
        self._ema_count = 0
        self._last_shape: tuple[int, int] | None = None

    def _sync_tensors(self) -> None:
        if self.device.startswith("cuda") and _HAS_TORCH:
            self._mean_t = torch.tensor(self._mean, device=self.device, dtype=torch.float32)
            self._scale_t = torch.tensor(self._scale, device=self.device, dtype=torch.float32)

    def _prepare_windows(self, data: Any) -> tuple[np.ndarray, int]:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            if self.channels != 1:
                raise ValueError(f"Expected {self.channels} channels, got 1D array")
            arr = arr[:, None]
        elif arr.ndim != 2 or arr.shape[1] != self.channels:
            raise ValueError(f"Expected shape (T,) or (T, {self.channels}), got {arr.shape}")
        orig_len = arr.shape[0]
        pad_len = (-orig_len) % self.window_size
        if pad_len:
            arr = np.pad(arr, ((0, pad_len), (0, 0)), mode="edge")
        windows = arr.reshape(-1, self.window_size, self.channels)
        return windows, orig_len

    def fit(self, data: Any) -> None:
        windows, _ = self._prepare_windows(data)
        if self.device.startswith("cuda") and _HAS_TORCH:
            with torch.inference_mode():
                sum_t = torch.zeros((self.channels,), device=self.device, dtype=torch.float64)
                total_n = 0
                for start in range(0, windows.shape[0], self.cuda_batch_windows):
                    b = torch.from_numpy(windows[start : start + self.cuda_batch_windows]).to(self.device)
                    sum_t += b.to(torch.float64).sum(dim=(0, 1))
                    total_n += b.shape[0] * b.shape[1]
                ch_mean_t = (sum_t / float(max(total_n, 1))).to(torch.float32)

                max_abs_t = torch.zeros((self.channels, self.window_size), device=self.device, dtype=torch.float32)
                for start in range(0, windows.shape[0], self.cuda_batch_windows):
                    b = torch.from_numpy(windows[start : start + self.cuda_batch_windows]).to(self.device)
                    centered = b - ch_mean_t.view(1, 1, self.channels)
                    coeffs = dct_1d_torch(centered, dct_type=1, axis=1, device=self.device)
                    batch_max = coeffs.abs().amax(dim=0).transpose(0, 1)
                    max_abs_t = torch.maximum(max_abs_t, batch_max)

                ch_mean = ch_mean_t.cpu().numpy().astype(np.float64)
                max_abs = np.maximum(max_abs_t.cpu().numpy().astype(np.float64), 1e-3)
        else:
            ch_mean = np.mean(windows, axis=(0, 1))
            centered = windows - ch_mean[None, None, :]
            coeffs = dct_1d(centered, dct_type=1, axis=1)
            max_abs = np.maximum(np.max(np.abs(coeffs), axis=0).T, 1e-3)

        alpha = 0.2 if self._ema_count > 0 else 1.0
        self._mean = (1.0 - alpha) * self._mean + alpha * ch_mean
        self._scale = (1.0 - alpha) * self._scale + alpha * max_abs
        self._sync_tensors()
        self._ema_count += 1
        self._fitted = True
        self.generation += 1
        self.cache.set(f"mean:{self.generation}", self._mean.tobytes())
        self.cache.set(f"scale:{self.generation}", self._scale.tobytes())
        self.cache.set("meta:generation", self.generation)

    def encode(self, data: Any) -> TokenIds:
        windows, orig_len = self._prepare_windows(data)
        self._last_shape = (orig_len, self.channels)
        if self.device.startswith("cuda") and _HAS_TORCH:
            if self._mean_t is None or self._scale_t is None:
                self._sync_tensors()
            scale_kept = self._scale_t[:, : self.keep_bins].transpose(0, 1).unsqueeze(0)
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(0, windows.shape[0], self.cuda_batch_windows):
                    b = torch.from_numpy(windows[start : start + self.cuda_batch_windows]).to(self.device)
                    centered = b - self._mean_t.view(1, 1, self.channels)
                    coeffs = dct_1d_torch(centered, dct_type=1, axis=1, device=self.device)
                    kept = coeffs[:, : self.keep_bins, :]
                    normed = torch.clamp(kept / scale_kept, -1.0, 1.0)
                    q = torch.round((normed + 1.0) * 0.5 * float(self.levels - 1)).to(torch.int64)
                    chunks.append(q.reshape(-1).cpu().numpy())
            return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

        centered = windows - self._mean[None, None, :]
        coeffs = dct_1d(centered, dct_type=1, axis=1)
        kept = coeffs[:, : self.keep_bins, :]
        scale_kept = self._scale[:, : self.keep_bins].T[None, :, :]
        normed = np.clip(kept / scale_kept, -1.0, 1.0)
        q = np.rint((normed + 1.0) * 0.5 * (self.levels - 1)).astype(np.int64)
        return q.reshape(-1)

    def getDecoder(self) -> "SensorDCT1Decoder":
        params = {
            "window_size": self.window_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "channels": self.channels,
            "levels": self.levels,
            "coeff_clip": self.coeff_clip,
        }
        decode_meta = {
            "fitted": self._fitted,
            "window_size": self.window_size,
            "keep_bins": self.keep_bins,
            "channels": self.channels,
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
        return SensorDCT1Decoder(
            manifest=manifest,
            mean=self._mean,
            scale=self._scale,
            fitted=self._fitted,
            device=self.device,
            cuda_batch_windows=self.cuda_batch_windows,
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
            "window_size": self.window_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "channels": self.channels,
            "dct_type": 1,
            "device": self.device,
            "cuda_available": is_cuda_available(),
            "ema_updates": self._ema_count,
            "memory_budget_bytes": MAX_MEMORY_BUDGET_BYTES,
            "disk_write_threshold": self.disk_write_threshold,
        }

    def save(self, path: Path | str) -> None:
        params = {
            "window_size": self.window_size,
            "keep_bins": self.keep_bins,
            "keep_ratio": self.keep_ratio,
            "channels": self.channels,
            "levels": self.levels,
            "coeff_clip": self.coeff_clip,
        }
        decode_meta = {
            "fitted": self._fitted,
            "window_size": self.window_size,
            "keep_bins": self.keep_bins,
            "channels": self.channels,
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
        write_portable_bundle(
            path,
            manifest,
            payload_bytes,
            arrays={"mean": self._mean, "scale": self._scale},
        )

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            self._cache_temp_dir.cleanup()

    def __enter__(self) -> "SensorDCT1Encoder":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class SensorDCT1Decoder(_Decoder):
    tokenizer_type: ClassVar[str] = "sensor_dct1_v4"

    def __init__(
        self,
        manifest: BundleManifest,
        mean: np.ndarray,
        scale: np.ndarray,
        *,
        fitted: bool = True,
        device: str = "auto",
        cuda_batch_windows: int = 4096,
    ) -> None:
        self._manifest = manifest
        self._mean = np.array(mean, dtype=np.float64, copy=True)
        self._scale = np.array(scale, dtype=np.float64, copy=True)
        self._fitted = bool(fitted)
        self.device = resolve_device(device)
        self.cuda_batch_windows = max(1, int(cuda_batch_windows))
        self._mean_t: Any = (
            torch.tensor(self._mean, device=self.device, dtype=torch.float32)
            if self.device.startswith("cuda") and _HAS_TORCH
            else None
        )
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
                "window_size": int(manifest.params["window_size"]),
                "keep_bins": int(manifest.params["keep_bins"]),
                "channels": int(manifest.params["channels"]),
                "dct_type": 1,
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
    ) -> "SensorDCT1Decoder":
        manifest, payload, arrays, _ = read_portable_bundle(path, cls.tokenizer_type)
        fitted = bool(payload.get("fitted", manifest.decode_meta.get("fitted", False)))
        return cls(
            manifest=manifest,
            mean=arrays["mean"],
            scale=arrays["scale"],
            fitted=fitted,
            device=device,
        )

    def decode(self, ids: TokenIds) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Cannot decode from an unfitted SensorDCT1Encoder bundle")
        arr = ensure_1d_ids(ids)
        window_size = int(self._manifest.params["window_size"])
        keep_bins = int(self._manifest.params["keep_bins"])
        channels = int(self._manifest.params["channels"])
        levels = int(self._manifest.params["levels"])
        unit = keep_bins * channels
        if arr.size % unit != 0:
            raise ValueError(f"Token length {arr.size} is not divisible by keep_bins*channels={unit}")
        n_win = arr.size // unit

        if self.device.startswith("cuda") and _HAS_TORCH and self._scale_t is not None and self._mean_t is not None:
            q_all = arr.reshape(n_win, keep_bins, channels)
            scale_kept = self._scale_t[:, :keep_bins].transpose(0, 1).unsqueeze(0)
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(0, n_win, self.cuda_batch_windows):
                    q_b = torch.from_numpy(q_all[start : start + self.cuda_batch_windows]).to(self.device)
                    q_b = torch.clamp(q_b, 0, levels - 1).to(torch.float32)
                    normed = (q_b / float(levels - 1)) * 2.0 - 1.0
                    coeffs = torch.zeros(
                        (q_b.shape[0], window_size, channels), device=self.device, dtype=torch.float32
                    )
                    coeffs[:, :keep_bins, :] = normed * scale_kept
                    windows = idct_1d_torch(coeffs, dct_type=1, axis=1, device=self.device)
                    windows = windows + self._mean_t.view(1, 1, channels)
                    chunks.append(windows.reshape(-1, channels).cpu().numpy().astype(np.float64))
            out = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        else:
            q = np.clip(arr, 0, levels - 1).reshape(n_win, keep_bins, channels)
            normed = (q.astype(np.float64) / (levels - 1)) * 2.0 - 1.0
            coeffs = np.zeros((n_win, window_size, channels), dtype=np.float64)
            coeffs[:, :keep_bins, :] = normed * self._scale[:, :keep_bins].T[None, :, :]
            windows = idct_1d(coeffs, dct_type=1, axis=1) + self._mean[None, None, :]
            out = windows.reshape(n_win * window_size, channels)

        last_shape = self._manifest.decode_meta.get("last_shape")
        if last_shape and int(last_shape[0]) <= out.shape[0]:
            out = out[: int(last_shape[0])]
        return out.reshape(-1) if channels == 1 else out

    @property
    def status(self) -> MappingProxyType[str, Any]:
        return self._status
