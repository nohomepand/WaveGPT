from abc import ABC, abstractmethod
from typing import Any, Sequence
import io


class _Tokenizer(ABC):
    @abstractmethod
    def encode(self, value: Any) -> list[int]:
        """Convert a value to token IDs."""

    @abstractmethod
    def decode(self, tokens: Sequence[int]) -> Any:
        """Convert token IDs back to a value."""

    @classmethod
    @abstractmethod
    def load(cls, stm: io.IOBase) -> "_Tokenizer":
        """Create an instance of this class from Byte-Coded stream data"""

    @classmethod
    def loads(cls, data: bytes) -> "_Tokenizer":
        return cls.load(io.BytesIO(data))

    @abstractmethod
    def dump(self, stm: io.IOBase) -> io.IOBase:
        """Save this instance to Byte-Coded stream data"""

    def dumps(self) -> bytes:
        stm = io.BytesIO()
        self.dump(stm)
        return stm.getvalue()

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Returns number of vocabulary size"""
