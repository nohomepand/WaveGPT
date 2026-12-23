import math
import io
import pickle
from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit

from .base import _Tokenizer


@njit(cache=True)
def _encode_audio(samples: np.ndarray, mu: float, max_abs: float, signed: bool) -> np.ndarray:
    tokens = np.empty(samples.size, dtype=np.float16)
    token_scale = 65535.0
    token_midpoint = token_scale / 2.0
    log_mu = math.log1p(mu)
    for i in range(samples.size):
        x = samples.flat[i] / max_abs
        if x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0
        if not signed:
            x = 2.0 * x - 1.0

        magnitude = math.log1p(mu * abs(x)) / log_mu
        if x >= 0.0:
            encoded = token_midpoint + token_midpoint * magnitude
        else:
            encoded = token_midpoint - token_midpoint * magnitude
        token = int(round(encoded))
        if token < 0:
            token = 0
        elif token > 65535:
            token = 65535
        tokens[i] = token
    return tokens


@njit(cache=True)
def _decode_audio(tokens: np.ndarray, mu: float, max_abs: float, signed: bool) -> np.ndarray:
    decoded = np.empty(tokens.size, dtype=np.float64)
    token_scale = 65535.0
    token_midpoint = token_scale / 2.0
    for i in range(tokens.size):
        y = (float(tokens[i]) - token_midpoint) / token_midpoint
        if y >= 0.0:
            sign = 1.0
        else:
            sign = -1.0
        magnitude = ((1.0 + mu) ** abs(y) - 1.0) / mu
        value = sign * magnitude
        if not signed:
            value = (value + 1.0) / 2.0
        decoded[i] = value * max_abs
    return decoded


def _as_float_array(value: Any) -> tuple[np.ndarray, np.dtype]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("audio data must be numeric")
    return np.asarray(array, dtype=np.float64), array.dtype


class AudioTokenizer(_Tokenizer):
    """Encode PCM audio as 8-bit mu-law tokens."""

    def __init__(
        self,
        channels: int = 1,
        sample_rate: int = 44100,
        bits_per_sample: int = 16,
        signed: bool = True,
        mu: int = 255,
        max_abs: float = 1.0,
        *,
        sampling_rate: int | None = None,
    ):
        if sampling_rate is not None:
            sample_rate = sampling_rate
        if isinstance(channels, bool) or not isinstance(channels, (int, np.integer)) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer, float)) or sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if isinstance(bits_per_sample, bool) or not isinstance(bits_per_sample, (int, np.integer)) or not 1 <= bits_per_sample <= 64:
            raise ValueError("bits_per_sample must be an integer between 1 and 64")
        if mu < 1:
            raise ValueError("mu must be positive")
        if max_abs <= 0:
            raise ValueError("max_abs must be positive")
        self.channels = int(channels)
        self.sample_rate = int(sample_rate)
        self.bits_per_sample = int(bits_per_sample)
        self.signed = bool(signed)
        self.mu = mu
        self.max_abs = max_abs
        self._shape: tuple[int, ...] | None = None

    def encode(self, samples: Any) -> np.ndarray:
        array, dtype = _as_float_array(samples)
        if array.ndim == 1:
            if self.channels != 1:
                raise ValueError("1D audio requires exactly one channel")
        elif array.ndim == 2:
            if array.shape[1] != self.channels:
                raise ValueError(f"audio must have {self.channels} channel(s)")
        else:
            raise ValueError("audio must be a 1D or channel-last 2D array")

        if np.issubdtype(dtype, np.integer):
            if self.signed:
                array = array / float(1 << (self.bits_per_sample - 1))
            else:
                array = array / float((1 << self.bits_per_sample) - 1)
        self._shape = array.shape
        if self.signed:
            array = np.clip(array, -1.0, 1.0)
        else:
            array = np.clip(array, 0.0, 1.0)
        return _encode_audio(array.ravel(), float(self.mu), float(self.max_abs), self.signed).reshape(array.shape)

    def decode(self, tokens: Sequence[int] | np.ndarray) -> np.ndarray:
        array = np.asarray(tokens)
        if array.size == 0:
            return np.empty((0,), dtype=np.float64)
        if np.any(array < 0) or np.any(array > 65535):
            raise ValueError("audio token must be in [0, 65535]")
        decoded = _decode_audio(
            array.astype(np.float64, copy=False).ravel(),
            float(self.mu),
            float(self.max_abs),
            self.signed,
        )
        if self._shape is not None:
            return decoded.reshape(self._shape)
        return decoded

    @property
    def vocab_size(self) -> int:
        return 65536

    @property
    def sampling_rate(self) -> int:
        return self.sample_rate

    @classmethod
    def load(cls, stm: io.IOBase) -> "AudioTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "AudioTokenizer":
            raise ValueError("invalid AudioTokenizer data")
        tokenizer = cls(
            channels=payload.get("channels", 1),
            sample_rate=payload.get("sample_rate", 44100),
            bits_per_sample=payload.get("bits_per_sample", 16),
            signed=payload.get("signed", True),
            mu=payload["mu"],
            max_abs=payload["max_abs"],
        )
        shape = payload["shape"]
        tokenizer._shape = None if shape is None else tuple(shape)
        return tokenizer

    def dump(self, stm: io.IOBase) -> io.IOBase:
        pickle.dump(
            {
                "type": "AudioTokenizer",
                "channels": self.channels,
                "sample_rate": self.sample_rate,
                "bits_per_sample": self.bits_per_sample,
                "signed": self.signed,
                "mu": self.mu,
                "max_abs": self.max_abs,
                "shape": None if self._shape is None else list(self._shape),
            },
            stm,
        )
        return stm
