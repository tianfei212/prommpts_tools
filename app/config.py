import os
from typing import Dict, Any
import os
import json


def get_env(name: str, default: Any | None = None) -> Any:
    value = os.getenv(name)
    return value if value is not None else default


def get_provider_name() -> str:
    """Return selected provider name from env, default to 'openai'."""
    return get_env("MODEL_PROVIDER", "openai").lower()


def load_provider_config() -> Dict[str, Any]:
    """Load provider configuration based on MODEL_PROVIDER env.

    Supported providers: 'openai', 'anthropic', 'gemini'.
    """
    provider = get_provider_name()

    if provider == "openai":
        return {
            "provider": "openai",
            "api_key": get_env("OPENAI_API_KEY", ""),
            "model": get_env("OPENAI_MODEL", "gpt-4o-mini"),
            "base_url": get_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "temperature": float(get_env("OPENAI_TEMPERATURE", "0.7")),
            "timeout": int(get_env("OPENAI_TIMEOUT", "60")),
        }

    if provider == "anthropic":
        return {
            "provider": "anthropic",
            "api_key": get_env("ANTHROPIC_API_KEY", ""),
            "model": get_env("ANTHROPIC_MODEL", "claude-3-5-sonnet-202410"),
            "base_url": get_env("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            "anthropic_version": get_env("ANTHROPIC_VERSION", "2023-06-01"),
            "temperature": float(get_env("ANTHROPIC_TEMPERATURE", "0.7")),
            "timeout": int(get_env("ANTHROPIC_TIMEOUT", "60")),
        }

    if provider == "gemini":
        return {
            "provider": "gemini",
            "api_key": get_env("GOOGLE_API_KEY", ""),
            "model": get_env("GEMINI_MODEL", "gemini-1.5-flash"),
            "base_url": get_env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"),
            "temperature": float(get_env("GEMINI_TEMPERATURE", "0.7")),
            "timeout": int(get_env("GEMINI_TIMEOUT", "60")),
        }

    if provider == "siliconflow":
        return {
            "provider": "siliconflow",
            "api_key": get_env("SILICONFLOW_API_KEY", ""),
            "model": get_env("SF_LLM_MODEL", "deepseek-ai/DeepSeek-V3"),
            "base_url": get_env("SF_BASE_URL", "https://api.siliconflow.cn/v1"),
            "temperature": float(get_env("SF_TEMPERATURE", get_env("OPENAI_TEMPERATURE", "0.7"))),
            "timeout": int(get_env("SF_TIMEOUT", get_env("OPENAI_TIMEOUT", "60"))),
            "verify_ssl": str(get_env("SF_VERIFY_SSL", "true")).lower() != "false",
        }

    # Fallback unknown provider config
    return {"provider": provider}


def get_vlm_provider_name() -> str:
    return get_env("VLM_PROVIDER", "gemini_vision").lower()


def load_vlm_provider_config() -> Dict[str, Any]:
    """Load VLM provider configuration based on VLM_PROVIDER env.

    Supported providers: 'openai_vision', 'gemini_vision', 'local_pillow'.
    """
    provider = get_vlm_provider_name()

    if provider == "openai_vision":
        return {
            "provider": "openai_vision",
            "api_key": get_env("OPENAI_API_KEY", ""),
            "model": get_env("OPENAI_VISION_MODEL", get_env("OPENAI_MODEL", "gpt-4o-mini")),
            "base_url": get_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "temperature": float(get_env("OPENAI_TEMPERATURE", "0.7")),
            "timeout": int(get_env("OPENAI_TIMEOUT", "60")),
        }

    if provider == "gemini_vision":
        return {
            "provider": "gemini_vision",
            "api_key": get_env("GOOGLE_API_KEY", ""),
            "model": get_env("GEMINI_VISION_MODEL", get_env("GEMINI_MODEL", "gemini-1.5-flash")),
            "base_url": get_env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"),
            "temperature": float(get_env("GEMINI_TEMPERATURE", "0.7")),
            "timeout": int(get_env("GEMINI_TIMEOUT", "60")),
        }

    if provider == "siliconflow_vlm":
        return {
            "provider": "siliconflow_vlm",
            "api_key": get_env("SILICONFLOW_API_KEY", ""),
            "model": get_env("SF_VLM_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct"),
            "base_url": get_env("SF_BASE_URL", "https://api.siliconflow.cn/v1"),
            "detail": get_env("SF_VLM_DETAIL", "low"),
            "timeout": int(get_env("SF_TIMEOUT", get_env("OPENAI_TIMEOUT", "60"))),
            "verify_ssl": str(get_env("SF_VERIFY_SSL", "true")).lower() != "false",
        }

    if provider == "local_pillow":
        return {
            "provider": "local_pillow",
            "temperature": 0.0,
            "timeout": 5,
        }

    return {"provider": provider}

# 新增：加载 prompts 配置
def load_prompts_config(path: str | None = None) -> Dict[str, Any]:
    """Load prompts configuration from JSON file.

    If path is not provided, default to `<this_dir>/prompts.json`.
    Returns empty dict on failure.
    """
    try:
        base_dir = os.path.dirname(__file__)
        cfg_path = path or os.path.join(base_dir, "prompts.json")
        if not os.path.isfile(cfg_path):
            return {}
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}