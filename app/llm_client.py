from __future__ import annotations
import json
import time
import re
from typing import Dict, Optional, List, Any, Callable

from .config import load_provider_config, get_provider_name
from .providers import LLMProvider, OpenAIProvider, AnthropicProvider, GeminiProvider, SiliconFlowProvider


class LLMClient:
    """Unified LLM client that supports multiple providers via env config."""

    def __init__(self, provider: LLMProvider, *, temperature: float = 0.7, timeout: int = 60):
        self.provider = provider
        self.temperature = temperature
        self.timeout = timeout
        # 统计信息
        self.query_count = 0
        self.total_tokens = 0

    @staticmethod
    def from_env() -> "LLMClient":
        cfg = load_provider_config()
        name = cfg.get("provider")
        temperature = cfg.get("temperature", 0.7)
        timeout = cfg.get("timeout", 60)

        if name == "openai":
            provider = OpenAIProvider(cfg.get("api_key", ""), cfg.get("model", "gpt-4o-mini"), cfg.get("base_url", "https://api.openai.com/v1"))
        elif name == "anthropic":
            provider = AnthropicProvider(cfg.get("api_key", ""), cfg.get("model", "claude-3-5-sonnet-202410"), cfg.get("base_url", "https://api.anthropic.com"), cfg.get("anthropic_version", "2023-06-01"))
        elif name == "gemini":
            provider = GeminiProvider(cfg.get("api_key", ""), cfg.get("model", "gemini-1.5-flash"), cfg.get("base_url", "https://generativelanguage.googleapis.com"))
        elif name == "siliconflow":
            provider = SiliconFlowProvider(
                cfg.get("api_key", ""),
                cfg.get("model", "deepseek-ai/DeepSeek-V3"),
                cfg.get("base_url", "https://api.siliconflow.cn/v1"),
                cfg.get("verify_ssl", True),
            )
        else:
            raise ValueError(f"Unsupported provider: {name}")
        return LLMClient(provider, temperature=temperature, timeout=timeout)

    def _complete_with_retry(self, messages: List[Dict[str, str]], *, temperature: Optional[float] = None, timeout: Optional[float] = None, max_retries: int = 2, backoff: float = 0.75) -> str:
        """Call provider.complete with simple retry/backoff for transient network errors."""
        temperature = self.temperature if temperature is None else temperature
        timeout = self.timeout if timeout is None else timeout
        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                result = self.provider.complete(messages, temperature=temperature, timeout=timeout)
                # 统计查询次数
                self.query_count += 1
                # 估算token消耗（简单估算：输入+输出字符数/4）
                input_text = " ".join([msg.get("content", "") for msg in messages])
                estimated_tokens = (len(input_text) + len(result)) // 4
                self.total_tokens += estimated_tokens
                return result
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                transient = ("timed out" in msg) or ("timeout" in msg) or ("network error" in msg)
                if attempt < max_retries and transient:
                    sleep_s = backoff * (2 ** attempt)
                    time.sleep(sleep_s)
                    continue
                break
        # If still failing, re-raise to be handled by caller's fallback
        raise last_err if last_err else RuntimeError("LLM call failed")

    def get_stats(self) -> Dict[str, int]:
        """获取查询统计信息"""
        return {
            "query_count": self.query_count,
            "total_tokens": self.total_tokens
        }

    def reset_stats(self):
        """重置统计信息"""
        self.query_count = 0
        self.total_tokens = 0

    def roles_and_responsibilities(self, film_type: str) -> Dict:
        """Ask LLM to return TOP1 role and responsibilities for a given film type."""
        sys = (
            "你是资深电影制作顾问。请基于给定影片类型，返回一个最关键的角色及职责（TOP1）。\n"
            "输出要求：严格 JSON 格式，仅包含一个对象：{\"role\":...,\"desc_cn\":...,\"desc_en\":...}。"
        )
        user = f"影片类型：{film_type}\n请只返回严格JSON。"
        messages = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        try:
            text = self._complete_with_retry(messages)
        except Exception as e:
            return {"role": "", "desc_cn": "", "desc_en": "", "raw_error": str(e)}
        # 清理可能的代码块包裹
        text_clean = text.strip()
        if text_clean.startswith("```"):
            parts = text_clean.split("```")
            if len(parts) >= 2:
                mid = parts[1]
                if mid.lower().startswith("json"):
                    mid = mid[4:].lstrip()
                text_clean = mid.strip()
        try:
            obj = json.loads(text_clean)
            # 规范字段
            top = {
                "role": str(obj.get("role") or obj.get("name") or obj.get("title") or ""),
                "desc_cn": str(obj.get("desc_cn") or obj.get("cn") or obj.get("description_cn") or obj.get("职责") or obj.get("描述") or ""),
                "desc_en": str(obj.get("desc_en") or obj.get("en") or obj.get("description_en") or obj.get("responsibilities_en") or ""),
            }
            return top
        except json.JSONDecodeError:
            return {"role": "", "desc_cn": text_clean, "desc_en": text_clean}

    def generate_prompts(self, user_input: str, image_summary: Optional[str] = None, film_type: Optional[str] = None, top_role: Optional[str] = None, top_desc_cn: Optional[str] = None, top_desc_en: Optional[str] = None, log_fn: Optional[Callable[[str], None]] = None) -> Dict[str, Dict[str, str]]:
        """Generate prompts via 4 separate calls, each specialized to one platform.

        - 身份设定示例："科幻概念设计师兼MidJourney模型的提示词专家"。
        - 职责：根据用户输入内容（和可选图像要素）生成该平台的中文与英文提示词。
        - 每个平台单独一次连接，最终聚合为统一结构。
        """
        style = str(film_type or "多风格")
        role = str(top_role or "资深创作策划")
        role_desc_cn = str(top_desc_cn or "").strip()
        role_desc_en = str(top_desc_en or "").strip()
        img = f"\n图像要素：{image_summary}" if image_summary else ""

        platform_guides = {
            "MidJourney": (
                "以英文为主、中文辅助；突出构图、材质、光影与镜头语言。\n"
                "在英文提示仅保留必要参数：--ar 与 --v；禁止自动追加 stylize/no。\n"
                "确保融合用户输入的核心语义，不要泛化到无关主题。"
            ),
            "即梦": (
                "以中文为主；强调风格标签（写实/二次元/赛博等）、主体与场景层次。\n"
                "可加入画质与比例说明（如 高清, 细节, 16:9）；需覆盖用户输入的核心意象。\n"
                "加入负面提示：噪点、过曝、扭曲、违和。"
            ),
            "可灵": (
                "注重商业视觉与产品表现；明确镜头、光源、材质与环境。\n"
                "可融入摄影参数（光圈/快门/ISO）或广告风格标签；紧扣用户输入主题。\n"
                "负面提示：畸变、色偏、过度锐化。"
            ),
            "google-nano-banana": (
                "偏概念研究与技术感；强调结构、模块、工艺与材料说明。\n"
                "英文提示中加入技术短语，中文给要点清单；围绕用户输入的技术意象展开。\n"
                "负面提示：冗余细节、过度复杂导致可读性差。"
            ),
            "vidu": (
                "针对视频生成；强调镜头机位、运动、光影节奏与叙事。\n"
                "中英均为单行纯文本；禁用任何以 -- 开头的参数；聚焦电影风格。\n"
                "可加入时间/场景过渡词（如 cut、fade），但保持简洁。"
            ),
        }

        def _sanitize_single_line(text: Any) -> str:
            if not isinstance(text, str):
                text = str(text)
            return re.sub(r"\s+", " ", text).strip()

        def _flatten_field(field: Any) -> str:
            if field is None:
                return ""
            if isinstance(field, str):
                return _sanitize_single_line(field)
            if isinstance(field, dict):
                parts = []
                for k, v in field.items():
                    k_s = _sanitize_single_line(str(k))
                    v_s = _sanitize_single_line(v)
                    if v_s:
                        parts.append(f"{k_s} {v_s}")
                    else:
                        parts.append(k_s)
                return _sanitize_single_line(", ".join(parts))
            if isinstance(field, (list, tuple)):
                parts = [_sanitize_single_line(x) for x in field if _sanitize_single_line(x)]
                return _sanitize_single_line(", ".join(parts))
            return _sanitize_single_line(field)

        def _strip_section_labels(text: str) -> str:
            cleaned = re.sub(r"\s*\d+\)\s*[^:：]+[:：]\s*", " ", text)
            return _sanitize_single_line(cleaned)

        def _normalize_midjourney(text: str) -> str:
            s = text
            # 清理可能导致解析异常的权重与标签
            s = s.replace("—", "-").replace("–", "-")
            s = re.sub(r"\bMJ:\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s-([a-zA-Z])", r" --\1", s)
            s = s.replace("::", ":")
            s = re.sub(r"\(([^)]+):\s*\d+(?:\.\d+)?\)", r"\1", s)
            # 统一版本并确保存在
            if re.search(r"--v\s*[0-9\.]+", s):
                s = re.sub(r"--v\s*[0-9\.]+", "--v 6.0", s)
            else:
                s += " --v 6.0"
            # 仅保留必要参数 --ar 与 --v
            if "--ar" not in s:
                s += " --ar 16:9"
            # 不自动添加 stylize/no，尊重用户或模型已有内容
            return _sanitize_single_line(s)

        def _inject_film_style_cn(text: str, film: Optional[str]) -> str:
            base = f"{film}电影风格" if film else "电影风格"
            if "电影风格" in text:
                return _sanitize_single_line(text)
            return _sanitize_single_line(f"{base}，{text}")

        def _inject_film_style_en(text: str) -> str:
            # 如果已包含 cinematic 相关词则不重复注入
            if re.search(r"\bcinematic\b", text, flags=re.IGNORECASE):
                return _sanitize_single_line(text)
            # 在参数前插入风格词
            parts = text.split(" --", 1)
            pre = parts[0].strip()
            post = (" --" + parts[1]) if len(parts) > 1 else ""
            pre2 = f"cinematic style, {pre}" if pre else "cinematic style"
            return _sanitize_single_line(f"{pre2} {post}")

        def _strip_mj_params(text: str) -> str:
            # 移除所有以双连字符开头的 MJ 风格参数片段（如 --ar, --v, --stylize, --no 等）
            if not text:
                return ""
            s = re.sub(r"\s--[a-zA-Z][\w-]*(?:\s+[\w.:/x-]+)?", " ", text)
            return _sanitize_single_line(s)

        def call_platform(platform: str) -> Dict[str, str]:
            identity = f"{style}风格的{role}兼{platform}模型的提示词专家"
            guide = platform_guides.get(platform, "请根据平台特点进行优化。")
            
            # 构建角色职责说明
            role_context = ""
            if role_desc_cn:
                role_context += f"\n你的专业背景：{role_desc_cn}"
            if role_desc_en:
                role_context += f"\nYour professional background: {role_desc_en}"
            if role_context:
                role_context += "\n请基于这个专业背景和视角来生成提示词，确保风格和专业度与角色身份一致。"
            
            sys = (
                "你现在的身份设定为：" + identity + "。" + role_context + "\n"
                "职责：根据用户输入的内容" + ("（包含图像要素）" if image_summary else "") + "生成该平台的中文与英文提示词。\n"
                "平台指南：" + guide + "\n"
                "严格约束：\n"
                "- cn 与 en 必须为单行纯文本字符串；\n"
                "- 禁止分段、禁止键值结构、禁止带序号或标签；\n"
                "- 必须体现电影风格；若提供影片类型则结合该风格；\n"
                "- MJ 英文仅保留 --ar 与 --v 两个必要参数；\n"
                "输出格式：严格 JSON，仅包含 {\"cn\":...,\"en\":...} 两个字段，且值为字符串。\n"
                "请避免多余解释或代码块，只返回 JSON。"
            )
            user = f"用户输入：{user_input}{img}\n只返回严格JSON。"
            messages = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
            # 按模型记录发起状态
            if log_fn:
                try:
                    log_fn(f"发起{platform}提示词生成…")
                except Exception:
                    pass
            try:
                text = self._complete_with_retry(messages)
            except Exception as e:
                msg = f"提示词生成失败：{e}"
                if log_fn:
                    try:
                        log_fn(f"{platform}提示词生成完成（失败）。")
                    except Exception:
                        pass
                return {"cn": msg, "en": msg}
            out = text.strip()
            if out.startswith("```"):
                parts = out.split("```")
                if len(parts) >= 2:
                    mid = parts[1]
                    if mid.lower().startswith("json"):
                        mid = mid[4:].lstrip()
                    out = mid.strip()
            try:
                obj = json.loads(out)
                cn = obj.get("cn") or obj.get("zh") or obj.get("chinese") or obj.get("cn_prompt")
                en = obj.get("en") or obj.get("english") or obj.get("en_prompt")
                cn_s = _flatten_field(cn)
                en_s = _flatten_field(en)
                cn_s = _strip_section_labels(cn_s)
                en_s = _strip_section_labels(en_s)
                # 注入电影风格（避免重复）
                cn_s = _inject_film_style_cn(cn_s, film_type)
                en_s = _inject_film_style_en(en_s)
                if platform == "MidJourney" and en_s:
                    en_s = _normalize_midjourney(en_s)
                else:
                    # 非 MJ 平台移除 MJ 参数
                    cn_s = _strip_mj_params(cn_s)
                    en_s = _strip_mj_params(en_s)
                if log_fn:
                    try:
                        log_fn(f"完成{platform}提示词生成。")
                    except Exception:
                        pass
                return {"cn": cn_s, "en": en_s}
            except json.JSONDecodeError:
                s = _strip_section_labels(_sanitize_single_line(out))
                # 注入电影风格（避免重复）
                s_cn = _inject_film_style_cn(s, film_type)
                s_en = _inject_film_style_en(s)
                if platform == "MidJourney":
                    s_en = _normalize_midjourney(s_en)
                else:
                    s_cn = _strip_mj_params(s_cn)
                    s_en = _strip_mj_params(s_en)
                if log_fn:
                    try:
                        log_fn(f"完成{platform}提示词生成。")
                    except Exception:
                        pass
                return {"cn": s_cn, "en": s_en}

        result = {
            "midjourney": call_platform("MidJourney"),
            "jimeng": call_platform("即梦"),
            "keling": call_platform("可灵"),
            "google_nano_banana": call_platform("google-nano-banana"),
            "vidu": call_platform("vidu"),
        }
        for k in ["midjourney", "jimeng", "keling", "google_nano_banana", "vidu"]:
            result[k].setdefault("cn", "")
            result[k].setdefault("en", "")
        return result


def get_llm_client_from_env() -> LLMClient:
    return LLMClient.from_env()