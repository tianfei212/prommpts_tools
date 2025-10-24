from __future__ import annotations
import json
from typing import List, Optional, Dict, Any

from .base import LLMProvider, Message
from ..http_client import post_json_raw


class SiliconFlowProvider(LLMProvider):
    name = "siliconflow"

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.siliconflow.cn/v1", verify_ssl: bool = True):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.verify_ssl = verify_ssl

    def complete(self, messages: List[Message], *, temperature: float = 0.7, timeout: int = 60) -> str:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            # 对于 DeepSeek-V3.1 系列，关闭思考模式可避免冗长输出
            "enable_thinking": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=timeout, verify_ssl=self.verify_ssl, log_ctx={"provider": self.name, "model": self.model})
        obj = json.loads(raw)
        return obj["choices"][0]["message"]["content"]