from __future__ import annotations
import json
import time
import re
from typing import Dict, Optional, List, Any, Callable
from concurrent.futures import ThreadPoolExecutor

from .config import load_provider_config, get_provider_name, load_prompts_config
from .providers import LLMProvider, OpenAIProvider, AnthropicProvider, GeminiProvider, SiliconFlowProvider

# 辅助函数：统一清理为单行
def _sanitize_single_line(s: Any) -> str:
    s = "" if s is None else str(s)
    return re.sub(r"\s+", " ", s).strip()

# 辅助函数：将字典或列表等结构扁平化为单行字符串
def _flatten_field(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return _sanitize_single_line(v)
    if isinstance(v, (list, tuple)):
        parts = [(_sanitize_single_line(x) if not isinstance(x, dict) else _sanitize_single_line(" ".join(str(val) for val in x.values()))) for x in v]
        return _sanitize_single_line(" ".join([p for p in parts if p]))
    if isinstance(v, dict):
        # 仅保留值，避免键标签
        parts = [str(val) for val in v.values()]
        return _sanitize_single_line(" ".join([p for p in parts if p]))
    return _sanitize_single_line(v)

# 移除常见的段落标签或前缀（如 中文: 英文: 提示词: 等）
def _strip_section_labels(s: str) -> str:
    if not s:
        return ""
    t = s
    # 去除常见标签前缀
    t = re.sub(r"^(?:\s*(?:cn|zh|中文|chinese)\s*[:：]\s*)", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:\s*(?:en|english|英文)\s*[:：]\s*)", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:\s*(?:prompt|提示词|提示)\s*[:：]\s*)", "", t, flags=re.IGNORECASE)
    # 去除类似 [cn] [en] 标签
    t = re.sub(r"\[(?:cn|zh|chinese|en|english|英文|中文)\]\s*", "", t, flags=re.IGNORECASE)
    return _sanitize_single_line(t)

# 在中文提示中注入影片风格（避免重复）
def _inject_film_style_cn(s: str, film_type: Optional[str]) -> str:
    if not s:
        return s or ""
    if film_type:
        # 如果已有风格字样或包含影片类型关键字则跳过
        if ("风格" in s) or (str(film_type) in s):
            return _sanitize_single_line(s)
        return _sanitize_single_line(f"{s}，电影风格：{film_type}")
    return _sanitize_single_line(s)

# 英文提示风格规范化（目前保持原样，主要用于去重）
def _inject_film_style_en(s: str) -> str:
    # 如需强制注入，可在此加入 film_type 参数，但现有调用未传入
    # 简单去重：将多余空白与重复的 'film style' 片段合并
    t = _sanitize_single_line(s)
    t = re.sub(r"(film\s+style\s*:\s*){2,}", r"film style: ", t, flags=re.IGNORECASE)
    return t

# 仅保留 --ar 与 --v 两个 MJ 参数，移除其他形如 --xxx 的参数
def _normalize_midjourney(s: str) -> str:
    if not s:
        return ""
    allowed = {"--ar", "--v"}
    tokens = _sanitize_single_line(s).split()
    kept = []
    for tok in tokens:
        if tok.startswith("--"):
            if any(tok.startswith(a) for a in allowed):
                kept.append(tok)
            # 其他 --xxx 参数丢弃
        else:
            kept.append(tok)
    return _sanitize_single_line(" ".join(kept))

# 非 MJ 平台移除所有以 -- 开头的参数
def _strip_mj_params(s: str) -> str:
    if not s:
        return ""
    tokens = _sanitize_single_line(s).split()
    kept = [tok for tok in tokens if not tok.startswith("--")]
    return _sanitize_single_line(" ".join(kept))


class LLMClient:
    """Unified LLM client that supports multiple providers via env config."""

    def __init__(self, provider: LLMProvider, *, temperature: float = 0.7, timeout: int = 60):
        self.provider = provider
        self.temperature = temperature
        self.timeout = timeout
        # 统计信息
        self.query_count = 0
        self.total_tokens = 0
        # 加载提示词配置（JSON）
        self.prompts = load_prompts_config()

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
        rr_cfg = (self.prompts.get("llm", {}).get("roles_and_responsibilities", {}))
        sys = rr_cfg.get("system") or (
            "你是资深电影制作顾问。请基于给定影片类型，返回一个最关键的角色及职责（TOP1）。\n"
            "输出要求：严格 JSON 格式，仅包含一个对象：{\"role\":...,\"desc_cn\":...,\"desc_en\":...}。"
        )
        user_tmpl = rr_cfg.get("user_template") or "影片类型：{film_type}\n请只返回严格JSON。"
        user = user_tmpl.format(film_type=film_type)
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

        gen_cfg = (self.prompts.get("llm", {}).get("generate", {}))
        platform_guides = gen_cfg.get("platform_guides") or {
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

        def call_platform(platform: str) -> Dict[str, str]:
            identity_tmpl = gen_cfg.get("identity_template", "{style}风格的{role}兼{platform}模型的提示词专家")
            identity = identity_tmpl.format(style=style, role=role, platform=platform)
            guide = platform_guides.get(platform, "请根据平台特点进行优化。")

            # 构建角色职责说明
            role_context = ""
            if role_desc_cn:
                role_context += f"\n{gen_cfg.get('role_context_prefix_cn', '你的专业背景：')}{role_desc_cn}"
            if role_desc_en:
                role_context += f"\n{gen_cfg.get('role_context_prefix_en', 'Your professional background: ')}{role_desc_en}"
            if role_context:
                role_context += "\n" + gen_cfg.get("role_context_suffix", "请基于这个专业背景和视角来生成提示词，确保风格和专业度与角色身份一致。")

            constraints = gen_cfg.get("constraints", (
                "- cn 与 en 必须为单行纯文本字符串；\n"
                "- 禁止分段、禁止键值结构、禁止带序号或标签；\n"
                "- 必须体现电影风格；若提供影片类型则结合该风格；\n"
                "- MJ 英文仅保留 --ar 与 --v 两个必要参数；"
            ))
            output_format = gen_cfg.get("output_format", (
                "输出格式：严格 JSON，仅包含 {\"cn\":...,\"en\":...} 两个字段，且值为字符串。\n"
                "请避免多余解释或代码块，只返回 JSON。"
            ))

            sys = (
                "你现在的身份设定为：" + identity + "。" + role_context + "\n"
                "职责：根据用户输入的内容" + ("（包含图像要素）" if image_summary else "") + "生成该平台的中文与英文提示词。\n"
                "平台指南：" + guide + "\n"
                "严格约束：\n" + constraints + "\n" + output_format
            )
            user_tmpl = gen_cfg.get("user_template", "用户输入：{user_input}{img}\n只返回严格JSON。")
            user = user_tmpl.format(user_input=user_input, img=img)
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

        platforms = {
            "midjourney": "MidJourney",
            "jimeng": "即梦",
            "keling": "可灵",
            "google_nano_banana": "google-nano-banana",
            "vidu": "vidu",
        }
        result = {}
        with ThreadPoolExecutor(max_workers=min(5, len(platforms))) as ex:
            future_map = {key: ex.submit(call_platform, plat) for key, plat in platforms.items()}
            for key, fut in future_map.items():
                result[key] = fut.result()
        for k in ["midjourney", "jimeng", "keling", "google_nano_banana", "vidu"]:
            result[k].setdefault("cn", "")
            result[k].setdefault("en", "")
        return result


def get_llm_client_from_env() -> LLMClient:
    return LLMClient.from_env()