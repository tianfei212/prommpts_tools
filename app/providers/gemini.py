from __future__ import annotations
import json
from typing import List, Optional, Dict, Any

from .base import LLMProvider, Message
from ..http_client import post_json_raw


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str, base_url: str = "https://generativelanguage.googleapis.com"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, messages: List[Message], *, temperature: float = 0.7, timeout: int = 60) -> str:
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": m["content"]} for m in messages]}],
            "generationConfig": {"temperature": temperature},
        }
        headers = {"Content-Type": "application/json"}
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=True, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        candidates = obj.get("candidates", [])
        if candidates:
            # Extract text from first candidate
            parts = candidates[0].get("content", {}).get("parts", [])
            for p in parts:
                if "text" in p:
                    return p["text"]
        return json.dumps(obj)