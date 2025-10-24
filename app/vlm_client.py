from __future__ import annotations
from typing import Optional

from .config import load_vlm_provider_config
from .vlm_providers import VLMProvider, OpenAIVisionProvider, GeminiVisionProvider, LocalPillowProvider, SiliconFlowVLMProvider


class VLMClient:
    def __init__(self, provider: VLMProvider, *, timeout: int = 60):
        self.provider = provider
        self.timeout = timeout
        # 统计信息
        self.query_count = 0
        self.total_tokens = 0

    @staticmethod
    def from_env() -> "VLMClient":
        cfg = load_vlm_provider_config()
        name = cfg.get("provider")
        timeout = cfg.get("timeout", 60)
        if name == "openai_vision":
            provider = OpenAIVisionProvider(cfg.get("api_key", ""), cfg.get("model", "gpt-4o-mini"), cfg.get("base_url", "https://api.openai.com/v1"))
        elif name == "gemini_vision":
            provider = GeminiVisionProvider(cfg.get("api_key", ""), cfg.get("model", "gemini-1.5-flash"), cfg.get("base_url", "https://generativelanguage.googleapis.com"))
        elif name == "siliconflow_vlm":
            provider = SiliconFlowVLMProvider(
                cfg.get("api_key", ""),
                cfg.get("model", "Qwen/Qwen3-VL-30B-A3B-Instruct"),
                cfg.get("base_url", "https://api.siliconflow.cn/v1"),
                detail=cfg.get("detail", "low"),
                verify_ssl=cfg.get("verify_ssl", True),
            )
        elif name == "local_pillow":
            provider = LocalPillowProvider()
        else:
            raise ValueError(f"Unsupported VLM provider: {name}")
        return VLMClient(provider, timeout=timeout)

    def analyze_image(self, image_bytes: bytes, *, hint_text: Optional[str] = None, image_type: Optional[str] = None) -> str:
        # 如果指定了图片类型，在提示文本中加入类型标注
        if image_type and hint_text is None:
            hint_text = f"请用中文与英文简要描述这张{image_type}的要素、风格与氛围。"
        elif image_type and hint_text:
            hint_text = f"[{image_type}] {hint_text}"
        text = self.provider.analyze(image_bytes, hint_text=hint_text, timeout=self.timeout)
        # 累计统计信息：轮次+Token（优先使用 Provider 的 usage；否则估算）
        self.query_count += 1
        try:
            tokens = self.provider.get_last_usage_tokens()
        except Exception:
            tokens = None
        if isinstance(tokens, int) and tokens > 0:
            self.total_tokens += tokens
        else:
            est = (len(hint_text or "") + len(text)) // 4
            self.total_tokens += est
        return text

    def get_stats(self):
        return {"query_count": self.query_count, "total_tokens": self.total_tokens}

    def reset_stats(self):
        self.query_count = 0
        self.total_tokens = 0