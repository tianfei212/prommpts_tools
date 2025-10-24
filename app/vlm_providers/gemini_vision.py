import base64
import json
from typing import Optional

from .base import VLMProvider
from ..http_client import post_json_raw


class GeminiVisionProvider(VLMProvider):
    name = "gemini_vision"

    def __init__(self, api_key: str, model: str, base_url: str = "https://generativelanguage.googleapis.com"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._last_tokens: Optional[int] = None

    def analyze(self, image_bytes: bytes, *, hint_text: Optional[str] = None, timeout: int = 60) -> str:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": hint_text or "请用中文与英文简要描述图片要素、风格与氛围。"},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": b64,
                            }
                        },
                    ],
                }
            ]
        }
        headers = {
            "Content-Type": "application/json",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=True, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        # record usage if present (Gemini usageMetadata.totalTokenCount)
        try:
            meta = obj.get("usageMetadata")
            if isinstance(meta, dict):
                self._last_tokens = int(meta.get("totalTokenCount") or 0)
            else:
                self._last_tokens = None
        except Exception:
            self._last_tokens = None
        # Extract first candidate text
        candidates = obj.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for p in parts:
                if "text" in p:
                    return p["text"]
        return json.dumps(obj)

    def get_last_usage_tokens(self) -> Optional[int]:
        return self._last_tokens