import base64
import json
from typing import Optional, List, Dict, Any

from .base import VLMProvider
from ..http_client import post_json_raw


class SiliconFlowVLMProvider(VLMProvider):
    name = "siliconflow_vlm"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.siliconflow.cn/v1", detail: str = "low", verify_ssl: bool = True):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.detail = detail  # low | high | auto
        self.verify_ssl = verify_ssl
        self._last_tokens: Optional[int] = None

    def analyze(self, image_bytes: bytes, *, hint_text: Optional[str] = None, timeout: int = 60) -> str:
        # 依据官方文档，图像消息采用 image_url + data URI 或远程URL；这里使用 base64 data URI
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"
        url = f"{self.base_url}/chat/completions"
        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri, "detail": self.detail}},
                    {"type": "text", "text": hint_text or "请用中文与英文简要描述图片要素、风格与氛围。"},
                ],
            }
        ]
        payload = {"model": self.model, "messages": messages}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=self.verify_ssl, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        # SiliconFlow 返回和 OpenAI 兼容的结构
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