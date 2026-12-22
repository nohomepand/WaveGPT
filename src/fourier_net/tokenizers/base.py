from abc import ABC, abstractmethod
from typing import Any, Sequence


class Tokenizer(ABC):
    @abstractmethod
    def encode(self, value: Any) -> list[int]:
        """Convert a value to token IDs."""

    @abstractmethod
    def decode(self, tokens: Sequence[int]) -> Any:
        """Convert token IDs back to a value."""
