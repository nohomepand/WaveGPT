import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit

from .base import Tokenizer


@njit(cache=True)
def _encode_audio(samples: np.ndarray, mu: float, max_abs: float) -> np.ndarray:
    tokens = np.empty(samples.size, dtype=np.uint8)
    log_mu = math.log1p(mu)
    for i in range(samples.size):
        x = samples.flat[i] / max_abs
        if x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0

        magnitude = math.log1p(mu * abs(x)) / log_mu
        if x >= 0.0:
            encoded = 127.5 + 127.5 * magnitude
        else:
            encoded = 127.5 - 127.5 * magnitude
        token = int(round(encoded))
        if token < 0:
            token = 0
        elif token > 255:
            token = 255
        tokens[i] = token
    return tokens


@njit(cache=True)
def _decode_audio(tokens: np.ndarray, mu: float, max_abs: float) -> np.ndarray:
    decoded = np.empty(tokens.size, dtype=np.float64)
    for i in range(tokens.size):
        y = (float(tokens[i]) - 127.5) / 127.5
        if y >= 0.0:
            sign = 1.0
        else:
            sign = -1.0
        magnitude = ((1.0 + mu) ** abs(y) - 1.0) / mu
        decoded[i] = sign * magnitude * max_abs
    return decoded


def _as_float_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("audio data must be numeric")
    return array


class AudioTokenizer(Tokenizer):
    """Encode normalized PCM audio as 8-bit mu-law tokens."""

    def __init__(self, mu: int = 255, max_abs: float = 1.0):
        if mu < 1:
            raise ValueError("mu must be positive")
        if max_abs <= 0:
            raise ValueError("max_abs must be positive")
        self.mu = mu
        self.max_abs = max_abs
        self._shape: tuple[int, ...] | None = None

    def encode(self, samples: Any) -> np.ndarray:
        array = _as_float_array(samples)
        self._shape = array.shape
        return _encode_audio(array.ravel(), float(self.mu), float(self.max_abs)).reshape(array.shape)

    def decode(self, tokens: Sequence[int] | np.ndarray) -> np.ndarray:
        array = np.asarray(tokens)
        if array.size == 0:
            return np.empty((0,), dtype=np.float64)
        if np.any(array < 0) or np.any(array > 255):
            raise ValueError("audio token must be in [0, 255]")
        decoded = _decode_audio(array.astype(np.uint16, copy=False).ravel(), float(self.mu), float(self.max_abs))
        if self._shape is not None:
            return decoded.reshape(self._shape)
        return decoded
