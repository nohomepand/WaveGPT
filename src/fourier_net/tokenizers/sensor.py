import io
import pickle
from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit

from .base import _Tokenizer


@njit(cache=True)
def _encode_sensor(
    values: np.ndarray,
    minimums: np.ndarray,
    maximums: np.ndarray,
    levels: int,
) -> np.ndarray:
    tokens = np.empty(values.size, dtype=np.int64)
    scale = levels - 1
    for i in range(values.shape[0]):
        for channel in range(values.shape[1]):
            normalized = (values[i, channel] - minimums[channel]) / (
                maximums[channel] - minimums[channel]
            )
            if normalized < 0.0:
                normalized = 0.0
            elif normalized > 1.0:
                normalized = 1.0
            tokens[i * values.shape[1] + channel] = int(round(normalized * scale))
    return tokens


@njit(cache=True)
def _decode_sensor(
    tokens: np.ndarray,
    rows: int,
    channels: int,
    minimums: np.ndarray,
    maximums: np.ndarray,
    levels: int,
) -> np.ndarray:
    result = np.empty((rows, channels), dtype=np.float64)
    scale = levels - 1
    for i in range(rows):
        for channel in range(channels):
            normalized = tokens[i * channels + channel] / scale
            result[i, channel] = (
                minimums[channel] + normalized * (maximums[channel] - minimums[channel])
            )
    return result


def _as_sensor_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value)
    if array.size == 0:
        raise ValueError("sensor data must not be empty")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("sensor data must be numeric")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim == 2:
        return array
    raise ValueError("sensor data must be 1D or 2D")


class SensorTokenizer(_Tokenizer):
    """Quantize 1D/2D sensor data, using a fixed or per-channel range."""

    def __init__(
        self,
        levels: int = 256,
        min_value: float | Sequence[float] | np.ndarray | None = None,
        max_value: float | Sequence[float] | np.ndarray | None = None,
    ):
        if levels < 2:
            raise ValueError("levels must be at least 2")
        self.levels = levels
        self.min_value = min_value
        self.max_value = max_value
        self._shape: tuple[int, ...] | None = None
        self._minimums: np.ndarray | None = None
        self._maximums: np.ndarray | None = None

    @staticmethod
    def _range_array(
        value: float | Sequence[float] | np.ndarray | None,
        channels: int,
        name: str,
    ) -> np.ndarray:
        if value is None:
            return np.zeros(channels, dtype=np.float64)
        if isinstance(value, (int, float, np.number)):
            return np.full(channels, float(value), dtype=np.float64)
        result = np.asarray(value, dtype=np.float64).reshape(-1)
        if result.size not in (1, channels):
            raise ValueError(f"{name} must have one value or one value per channel")
        if result.size == 1:
            return np.full(channels, float(result[0]), dtype=np.float64)
        return result

    def encode(self, values: Any) -> np.ndarray:
        if hasattr(values, "detach"):
            values = values.detach().cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        original = np.asarray(values)
        matrix = _as_sensor_array(values)
        channels = matrix.shape[1]
        minimums = self._range_array(self.min_value, channels, "min_value")
        maximums = self._range_array(self.max_value, channels, "max_value")
        if np.any(maximums <= minimums):
            raise ValueError("each max_value must be greater than min_value")

        self._shape = original.shape if original.ndim in (1, 2) else matrix.shape
        self._minimums = minimums
        self._maximums = maximums
        return _encode_sensor(matrix, minimums, maximums, self.levels)

    def decode(self, tokens: Sequence[int] | np.ndarray) -> np.ndarray:
        if self._shape is None or self._minimums is None or self._maximums is None:
            raise RuntimeError("call encode before decode")
        array = np.asarray(tokens)
        if np.any(array < 0) or np.any(array > self.levels - 1):
            raise ValueError(f"sensor token must be in [0, {self.levels - 1}]")
        rows = int(np.prod(self._shape)) if len(self._shape) == 1 else self._shape[0]
        channels = 1 if len(self._shape) == 1 else self._shape[1]
        if array.size != rows * channels:
            raise ValueError("token count does not match the most recently encoded sensor shape")
        result = _decode_sensor(
            array.astype(np.int64, copy=False).ravel(),
            rows,
            channels,
            self._minimums,
            self._maximums,
            self.levels,
        )
        return result.reshape(-1) if len(self._shape) == 1 else result

    @property
    def vocab_size(self) -> int:
        return self.levels

    @classmethod
    def load(cls, stm: io.IOBase) -> "SensorTokenizer":
        payload = pickle.load(stm)
        if payload.get("type") != "SensorTokenizer":
            raise ValueError("invalid SensorTokenizer data")
        tokenizer = cls(
            levels=payload["levels"],
            min_value=payload["min_value"],
            max_value=payload["max_value"],
        )
        shape = payload["shape"]
        tokenizer._shape = None if shape is None else tuple(shape)
        tokenizer._minimums = None if payload["minimums"] is None else np.array(payload["minimums"], dtype=np.float64)
        tokenizer._maximums = None if payload["maximums"] is None else np.array(payload["maximums"], dtype=np.float64)
        return tokenizer

    def dump(self, stm: io.IOBase) -> io.IOBase:
        pickle.dump(
            {
                "type": "SensorTokenizer",
                "levels": self.levels,
                "min_value": self.min_value,
                "max_value": self.max_value,
                "shape": None if self._shape is None else list(self._shape),
                "minimums": None if self._minimums is None else self._minimums.tolist(),
                "maximums": None if self._maximums is None else self._maximums.tolist(),
            },
            stm,
        )
        return stm
