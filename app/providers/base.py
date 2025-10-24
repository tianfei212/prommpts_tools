from __future__ import annotations
import abc
from typing import List, Dict, Optional


Message = Dict[str, str]  # {"role": "system|user|assistant", "content": "..."}


class LLMProvider(abc.ABC):
    name: str

    @abc.abstractmethod
    def complete(self, messages: List[Message], *, temperature: float = 0.7, timeout: int = 60) -> str:
        """Send chat-style messages and return assistant content as string."""
        raise NotImplementedError

    def _concat_messages(self, messages: List[Message]) -> str:
        """Utility: concat messages into single user text for providers that don't support roles."""
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"[{role}]\n{content}\n")
        return "\n".join(parts)