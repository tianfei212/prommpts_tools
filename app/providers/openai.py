from __future__ import annotations
import json
from typing import List, Optional, Dict, Any

from .base import LLMProvider, Message
from ..http_client import post_json_raw


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, messages: List[Message], *, temperature: float = 0.7, timeout: int = 60) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=True, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        return obj["choices"][0]["message"]["content"]