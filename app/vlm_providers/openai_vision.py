import base64
import json
from typing import Optional

from .base import VLMProvider
from ..http_client import post_json_raw


class OpenAIVisionProvider(VLMProvider):
    name = "openai_vision"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._last_tokens: Optional[int] = None

    def analyze(self, image_bytes: bytes, *, hint_text: Optional[str] = None, timeout: int = 60) -> str:
        # Use chat/completions with image_url using data URI
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"
        url = f"{self.base_url}/chat/completions"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": hint_text or "请用中文与英文简要描述图片要素、风格与氛围。"},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 512,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=True, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        # record usage if present
        try:
            if isinstance(obj.get("usage"), dict):
                self._last_tokens = int(obj["usage"].get("total_tokens") or 0)
            else:
                self._last_tokens = None
        except Exception:
            self._last_tokens = None
        return obj["choices"][0]["message"]["content"]

    def get_last_usage_tokens(self) -> Optional[int]:
        return self._last_tokens