from __future__ import annotations
import abc
from typing import Optional


class VLMProvider(abc.ABC):
    name: str

    @abc.abstractmethod
    def analyze(self, image_bytes: bytes, *, hint_text: Optional[str] = None, timeout: int = 60) -> str:
        """Analyze image and return textual summary in Chinese (with optional English).
        Providers should aim to return concise CN+EN summary separated by a delimiter.
        """
        raise NotImplementedError

    def get_last_usage_tokens(self) -> Optional[int]:
        """Optional hook: providers may report token usage of the last call.
        Return None if the provider doesn't supply usage info.
        """
        return None