from __future__ import annotations
import json
from typing import List, Optional, Dict, Any

from .base import LLMProvider, Message
from ..http_client import post_json_raw


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.anthropic.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, messages: List[Message], *, temperature: float = 0.7, timeout: int = 60) -> str:
        url = f"{self.base_url}/messages"
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "messages": messages,
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=True, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        # Extract text from content list
        content = obj.get("content", [])
        for c in content:
            if c.get("type") == "text":
                return c.get("text", "")
        return json.dumps(obj)