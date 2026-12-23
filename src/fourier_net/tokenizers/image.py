import io
import pickle
from typing import Any

import numpy as np
from numba import njit

from .base import _Tokenizer


@njit(cache=True)
def _encode_image_2d(data: np.ndarray, patch_size: int, levels: int) -> np.ndarray:
    height = data.shape[0]
    width = data.shape[1]
    tokens = np.empty(height * width, dtype=np.int64)
    scale = levels - 1
    token_index = 0
    for y0 in range(0, height, patch_size):
        for x0 in range(0, width, patch_size):
            for y in range(y0, y0 + patch_size):
                for x in range(x0, x0 + patch_size):
                    value = data[y, x]
                    if value < 0.0:
                        value = 0.0
                    elif value > 1.0:
                        value = 1.0
                    tokens[token_index] = int(round(value * scale))
                    token_index += 1
    return tokens


@njit(cache=True)
def _encode_image_3d(data: np.ndarray, patch_size: int, levels: int) -> np.ndarray:
    height = data.shape[0]
    width = data.shape[1]
    channels = data.shape[2]
    tokens = np.empty(height * width * channels, dtype=np.int64)
    scale = levels - 1
    token_index = 0
    for y0 in range(0, height, patch_size):
        for x0 in range(0, width, patch_size):
            for y in range(y0, y0 + patch_size):
                for x in range(x0, x0 + patch_size):
                    for channel in range(channels):
                        value = data[y, x, channel]
                        if value < 0.0:
                            value = 0.0
                        elif value > 1.0:
                            value = 1.0
                        tokens[token_index] = int(round(value * scale))
                        token_index += 1
    return tokens


@njit(cache=True)
def _decode_image_2d(tokens: np.ndarray, height: int, width: int, patch_size: int, levels: int) -> np.ndarray:
    result = np.zeros((height, width), dtype=np.float64)
    scale = levels - 1
    token_index = 0
    for y0 in range(0, height, patch_size):
        for x0 in range(0, width, patch_size):
            for y in range(y0, y0 + patch_size):
                for x in range(x0, x0 + patch_size):
                    result[y, x] = tokens[token_index] / scale
                    token_index += 1
    return result


@njit(cache=True)
def _decode_image_3d(
    tokens: np.ndarray,
    height: int,
    width: int,
    channels: int,
    patch_size: int,
    levels: int,
) -> np.ndarray:
    result = np.zeros((height, width, channels), dtype=np.float64)
    scale = levels - 1
    token_index = 0
    for y0 in range(0, height, patch_size):
        for x0 in range(0, width, patch_size):
            for y in range(y0, y0 + patch_size):
                for x in range(x0, x0 + patch_size):
                    for channel in range(channels):
                        result[y, x, channel] = tokens[token_index] / scale
                        token_index += 1
    return result


def _pil_to_ndarray(image: Any) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("PIL/Pillow is required to use PIL.Image input") from exc

    if isinstance(image, Image.Image):
        return image
    return None


def _is_numpy_array(value: Any) -> bool:
    return value.__class__.__module__.startswith("numpy") and value.__class__.__name__ == "ndarray"


def _as_ndarray(image: Any) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("numpy is required for ndarray or PIL image inputs") from exc

    pil_image = _pil_to_ndarray(image)
    if pil_image is not None:
        image = pil_image

    if hasattr(image, "mode") and hasattr(image, "convert") and hasattr(image, "size"):
        # Avoid importing PIL types in the common ndarray path, while supporting
        # Pillow's Image.Image as a plain, de facto image input.
        try:
            import PIL.Image
        except ImportError as exc:
            raise ImportError("PIL/Pillow is required for PIL image inputs") from exc
        if isinstance(image, PIL.Image.Image):
            if image.mode == "P":
                return np.asarray(image.convert("RGB"))
            return np.asarray(image)

    if _is_numpy_array(image):
        return image

    if hasattr(image, "detach"):
        image = image.detach().cpu()
    if hasattr(image, "numpy"):
        image = image.numpy()
        if _is_numpy_array(image):
            return image

    raise TypeError("image must be a numpy.ndarray or PIL.Image.Image")


def _normalise_data(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.integer):
        if np.issubdtype(data.dtype, np.signedinteger):
            info = np.iinfo(data.dtype)
            return ((data.astype(np.float64) - info.min) / (info.max - info.min))
        return data.astype(np.float64) / float(np.iinfo(data.dtype).max)

    result = data.astype(np.float64)
    if np.any(result > 1.0) and np.all(result >= 0.0) and np.max(result) <= 255.0:
        result = result / 255.0
    return np.clip(result, 0.0, 1.0)


class ImageTokenizer(_Tokenizer):
    """Tokenize NumPy or Pillow images into even-sized n x n patches.

    The image height and width must be divisible by ``patch_size``. Grayscale
    (H x W) and RGB-like channel-last arrays (H x W x C) are supported.
    ``numpy.ndarray`` and ``PIL.Image.Image`` are the standard inputs.
    Pixels are quantized to ``levels`` bins and flat patch-major token IDs
    are returned.
    """

    def __init__(self, patch_size: int = 16, levels: int = 256):
        if patch_size <= 0 or patch_size % 2 != 0:
            raise ValueError("patch_size must be a positive even integer")
        if levels < 2:
            raise ValueError("levels must be at least 2")
        self.patch_size = patch_size
        self.levels = levels
        self._shape: tuple[int, int, int] | None = None

    def encode(self, image: Any) -> np.ndarray:
        data = _as_ndarray(image)
        if not isinstance(data, np.ndarray) or data.ndim not in (2, 3):
            raise ValueError("image ndarray must have shape H x W or H x W x C")
        if data.size == 0:
            raise ValueError("image must not be empty")

        if data.ndim == 3:
            if data.shape[-1] not in (1, 3, 4):
                if data.shape[0] in (1, 3, 4):
                    data = np.moveaxis(data, 0, -1)
                else:
                    raise ValueError("channel-last image must have 1, 3, or 4 channels")
            channels = int(data.shape[-1])
        else:
            channels = 1

        height, width = data.shape[:2]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image height and width must be divisible by patch_size")

        normalized = _normalise_data(data)
        self._shape = (height, width, channels)
        if channels == 1:
            if normalized.ndim == 3:
                normalized = normalized[..., 0]
            return _encode_image_2d(normalized, self.patch_size, self.levels)
        return _encode_image_3d(normalized, self.patch_size, self.levels)

    def decode(self, tokens: Sequence[int] | np.ndarray) -> np.ndarray:
        if self._shape is None:
            raise RuntimeError("call encode before decode")

        height, width, channels = self._shape
        expected = height * width * channels
        token_array = np.asarray(tokens)
        if token_array.size != expected:
            raise ValueError("token count does not match the most recently encoded image")
        if np.any(token_array < 0) or np.any(token_array > self.levels - 1):
            raise ValueError(f"image token must be in [0, {self.levels - 1}]")
        token_array = token_array.astype(np.int64, copy=False).ravel()
        if channels == 1:
            return _decode_image_2d(
                token_array, height, width, self.patch_size, self.levels
            )
        return _decode_image_3d(
            token_array, height, width, channels, self.patch_size, self.levels
        )

    @property
    def vocab_size(self) -> int:
        return self.levels

    @classmethod
    def load(cls, stm: io.IOBase) -> "ImageTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "ImageTokenizer":
            raise ValueError("invalid ImageTokenizer data")
        tokenizer = cls(patch_size=payload["patch_size"], levels=payload["levels"])
        shape = payload["shape"]
        tokenizer._shape = None if shape is None else tuple(shape)
        return tokenizer

    def dump(self, stm: io.IOBase) -> io.IOBase:
        pickle.dump(
            {
                "type": "ImageTokenizer",
                "patch_size": self.patch_size,
                "levels": self.levels,
                "shape": None if self._shape is None else list(self._shape),
            },
            stm,
        )
        return stm
