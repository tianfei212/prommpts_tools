from __future__ import annotations
from typing import Optional
from io import BytesIO
from PIL import Image, ImageStat

from .base import VLMProvider


class LocalPillowProvider(VLMProvider):
    name = "local_pillow"

    def analyze(self, image_bytes: bytes, *, hint_text: Optional[str] = None, timeout: int = 60) -> str:
        # Basic heuristic summary using Pillow: size, average color, aspect ratio
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        stat = ImageStat.Stat(img)
        r, g, b = [int(x) for x in stat.mean]
        aspect = round(w / h, 2) if h else 0
        cn = f"图像尺寸{w}x{h}，纵横比{aspect}，平均色彩RGB({r},{g},{b})。"
        en = f"Image size {w}x{h}, aspect {aspect}, average RGB({r},{g},{b})."
        return cn + "\n" + en