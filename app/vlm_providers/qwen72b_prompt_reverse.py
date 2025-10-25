import base64
import json
import re
from typing import Optional, Dict, Any, List

from ..http_client import post_json_raw
from ..config import get_env, load_prompts_config


class Qwen72BPromptReverse:
    """
    Use SiliconFlow-hosted Qwen 72B (vision-language) to analyze an image
    and reverse-engineer concise prompts.

    Environment vars used:
    - SILICONFLOW_API_KEY
    - SF_BASE_URL (default: https://api.siliconflow.cn/v1)
    - SF_QWEN72B_MODEL (default: Qwen/Qwen2-VL-72B-Instruct)
    - SF_VERIFY_SSL (default: true)
    - SF_TIMEOUT (fallback to OPENAI_TIMEOUT or 60)
    """

    def __init__(self):
        self.api_key = get_env("SILICONFLOW_API_KEY", "")
        self.base_url = (get_env("SF_BASE_URL", "https://api.siliconflow.cn/v1") or "https://api.siliconflow.cn/v1").rstrip("/")
        self.model = get_env("SF_QWEN72B_MODEL", "Qwen/Qwen2-VL-72B-Instruct")
        self.verify_ssl = str(get_env("SF_VERIFY_SSL", "true")).lower() != "false"
        try:
            self.timeout = int(get_env("SF_TIMEOUT", get_env("OPENAI_TIMEOUT", "60")))
        except Exception:
            self.timeout = 60
        # 载入 prompts 配置
        self.prompts = load_prompts_config().get("qwen_reverse", {})

    def _normalize_mj(self, text: str) -> str:
        s = text or ""
        s = s.replace("—", "-").replace("–", "-")
        s = re.sub(r"\s-([a-zA-Z])", r" --\1", s)
        s = s.replace("::", ":")
        s = re.sub(r"\(([^)]+):\s*\d+(?:\.\d+)?\)", r"\1", s)
        if re.search(r"--v\s*[0-9\.]+", s):
            s = re.sub(r"--v\s*[0-9\.]+", "--v 6.0", s)
        else:
            s += " --v 6.0"
        if "--ar" not in s:
            s += " --ar 16:9"
        return re.sub(r"\s+", " ", s).strip()

    def analyze_and_reverse(self, image_bytes: bytes, *, film_type: Optional[str] = None, user_input: Optional[str] = None) -> Dict[str, str]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"
        url = f"{self.base_url}/chat/completions"
        identity = self.prompts.get("identity") or "你是资深影像分析与提示词反推专家，擅长为多平台生成简洁可用的单行提示。"
        guide = self.prompts.get("guide") or (
            "目标：\n"
            "1) 输出更细分的内容分析（CN/EN）：元素、细节、光影、运镜，以及风格说明与导演风格；\n"
            "2) 提供简洁双语总体分析（CN/EN），突出主体与氛围；\n"
            "3) 基于图像要素与影片类型反推可直接使用的提示词（CN/EN）；\n"
            "4) 额外提供 MidJourney 英文反推，仅保留 --ar 与 --v，版本统一 --v 6.0；\n"
            "5) 所有输出均需为单行纯文本；除 MJ 英文反推外，禁止出现以 -- 开头的参数；\n"
            "6) 反推文本需包含 '电影风格/cinematic style'，若已包含则不重复。"
        )
        system_prefix = self.prompts.get("system_prefix") or "输出严格 JSON，不要代码块，不要多余说明："
        json_schema = self.prompts.get("json_schema") or (
            "{"
            "\"analysis_cn\": \"...\","  # 总体分析（中文）\n"
            "\"analysis_en\": \"...\","  # Overall analysis (EN)\n"
            "\"elements_cn\": \"...\","   # 元素（中文）\n"
            "\"elements_en\": \"...\","   # Elements (EN)\n"
            "\"details_cn\": \"...\","    # 细节（中文）\n"
            "\"details_en\": \"...\","    # Details (EN)\n"
            "\"lighting_cn\": \"...\","   # 光影（中文）\n"
            "\"lighting_en\": \"...\","   # Lighting (EN)\n"
            "\"camera_cn\": \"...\","     # 运镜（中文）\n"
            "\"camera_en\": \"...\","     # Camera movement (EN)\n"
            "\"style_cn\": \"...\","      # 风格说明（中文）\n"
            "\"style_en\": \"...\","      # Style notes (EN)\n"
            "\"director_style_cn\": \"...\","  # 导演风格（中文）\n"
            "\"director_style_en\": \"...\","  # Director style (EN)\n"
            "\"reverse_cn\": \"...\","    # 反推提示（中文）\n"
            "\"reverse_en\": \"...\","    # Reverse prompt (EN)\n"
            "\"reverse_mj_en\": \"...\""    # MJ 英文反推\n"
            "}"
        )
        system = identity + "\n" + guide + "\n" + system_prefix + json_schema

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": system,
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}},
                    {"type": "text", "text": (self.prompts.get("user_template") or "影片类型：{film}\n用户输入（参考）：{user_input}").format(film=(film_type or "电影风格"), user_input=(user_input or ""))},
                ],
            },
        ]
        payload = {"model": self.model, "messages": messages}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        raw = post_json_raw(url, headers=headers, payload=payload, timeout=self.timeout, verify_ssl=self.verify_ssl, log_ctx={"provider": "siliconflow", "model": self.model})
        obj = json.loads(raw)
        txt = obj["choices"][0]["message"]["content"].strip()
        # try parse JSON directly; if wrapped in code fences, strip
        if txt.startswith("```"):
            parts = txt.split("```")
            if len(parts) >= 2:
                mid = parts[1]
                if mid.lower().startswith("json"):
                    mid = mid[4:].lstrip()
                txt = mid.strip()
        try:
            data = json.loads(txt)
        except json.JSONDecodeError:
            # fallback: pack all into analysis_cn and leave others empty
            data = {
                "analysis_cn": txt,
                "analysis_en": "",
                "elements_cn": "",
                "elements_en": "",
                "details_cn": "",
                "details_en": "",
                "lighting_cn": "",
                "lighting_en": "",
                "camera_cn": "",
                "camera_en": "",
                "style_cn": "",
                "style_en": "",
                "director_style_cn": "",
                "director_style_en": "",
                "reverse_cn": "",
                "reverse_en": "",
                "reverse_mj_en": "",
            }

        # normalize MJ
        if isinstance(data.get("reverse_mj_en"), str):
            data["reverse_mj_en"] = self._normalize_mj(data["reverse_mj_en"])
        # ensure single-line for all expected keys
        keys = [
            "analysis_cn", "analysis_en",
            "elements_cn", "elements_en",
            "details_cn", "details_en",
            "lighting_cn", "lighting_en",
            "camera_cn", "camera_en",
            "style_cn", "style_en",
            "director_style_cn", "director_style_en",
            "reverse_cn", "reverse_en", "reverse_mj_en",
        ]
        for k in keys:
            v = data.get(k, "")
            if not isinstance(v, str):
                v = str(v)
            data[k] = re.sub(r"\s+", " ", v).strip()
        return data