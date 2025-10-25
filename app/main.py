from __future__ import annotations
import os
import base64
import json
from typing import Optional, List, Dict, Any

# 加载 .env（如果可用），以支持在开发中通过环境变量配置提供商
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from fastapi import FastAPI, Request, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from .llm_client import get_llm_client_from_env
from .vlm_client import VLMClient
import logging
import uuid
import asyncio
from .vlm_providers.qwen72b_prompt_reverse import Qwen72BPromptReverse
from threading import RLock

app = FastAPI(title="提示词生成与管理系统")

# 开启 CORS，避免浏览器预检触发 405
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static & templates
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # 初始访问不带结果
    return templates.TemplateResponse("index.html", {"request": request})


# 允许 GET /workflow 重定向到首页，避免 405 错误
@app.get("/workflow")
async def workflow_get_redirect():
    return RedirectResponse(url="/")

# 也处理带斜杠的 /workflow/，避免不同 URL 导致 405
@app.get("/workflow/")
async def workflow_get_redirect_slash():
    return RedirectResponse(url="/")

# 兼容 IDE 预览环境可能请求的 Vite 客户端脚本，返回空内容以避免 404 噪音
@app.get("/@vite/client")
async def vite_client_stub():
    return HTMLResponse("", media_type="application/javascript")


@app.post("/workflow", response_class=HTMLResponse)
async def workflow(
    request: Request,
    film_type: str = Form(...),
    user_input: str = Form(...),
    image_subject: UploadFile = File(None),
    image_background: UploadFile = File(None),
    image_style: UploadFile = File(None),
):
    # Initialize LLM client（始终需要）
    llm = get_llm_client_from_env()
    # 重置统计信息
    llm.reset_stats()

    # 进度日志
    progress_logs: List[str] = []
    def add_log(s: str):
        progress_logs.append(str(s))

    # Step 1: roles & responsibilities (TOP1)
    add_log("发起角色任务查询…")
    top = llm.roles_and_responsibilities(film_type)
    add_log("接收到角色查询结果…")
    top_role: Optional[str] = None
    top_desc_cn: Optional[str] = None
    top_desc_en: Optional[str] = None
    roles_error: Optional[str] = None
    try:
        if isinstance(top, dict):
            top_role = str(top.get("role") or "").strip()
            top_desc_cn = str(top.get("desc_cn") or "").strip()
            top_desc_en = str(top.get("desc_en") or "").strip()
            if isinstance(top.get("raw_error"), str):
                roles_error = top.get("raw_error")
    except Exception:
        roles_error = roles_error or ""

    # Step 2: 读取图片
    image_subject_summary: Optional[str] = None
    image_background_summary: Optional[str] = None
    image_style_summary: Optional[str] = None
    image_subject_base64: Optional[str] = None
    image_background_base64: Optional[str] = None
    image_style_base64: Optional[str] = None

    data_subject = None
    data_background = None
    data_style = None
    vlm_client: Optional[VLMClient] = None
    if image_subject and getattr(image_subject, "filename", "").strip() and getattr(image_subject, "content_type", "").startswith("image/"):
        data_subject = await image_subject.read()
    if image_background and getattr(image_background, "filename", "").strip() and getattr(image_background, "content_type", "").startswith("image/"):
        data_background = await image_background.read()
    if image_style and getattr(image_style, "filename", "").strip() and getattr(image_style, "content_type", "").startswith("image/"):
        data_style = await image_style.read()
    add_log(f"读取图片完成（主体：{'有' if data_subject else '无'}，背景：{'有' if data_background else '无'}，风格：{'有' if data_style else '无'}）")

    # Step 2.1: 传统 VLM 简要分析（保留）
    if any([data_subject, data_background, data_style]):
        vlm_client = VLMClient.from_env()
        subj_task = None
        back_task = None
        style_task = None
        if data_subject:
            add_log("发起主体图简要分析…")
            image_subject_base64 = base64.b64encode(data_subject).decode("ascii")
            subj_task = asyncio.create_task(asyncio.to_thread(vlm_client.analyze_image, data_subject, image_type="主体图"))
        if data_background:
            add_log("发起背景图简要分析…")
            image_background_base64 = base64.b64encode(data_background).decode("ascii")
            back_task = asyncio.create_task(asyncio.to_thread(vlm_client.analyze_image, data_background, image_type="背景图"))
        if data_style:
            add_log("发起风格图简要分析…")
            image_style_base64 = base64.b64encode(data_style).decode("ascii")
            style_task = asyncio.create_task(asyncio.to_thread(vlm_client.analyze_image, data_style, image_type="风格图"))
        # 并发等待各分析结果
        try:
            if subj_task:
                image_subject_summary = await subj_task
                add_log("完成主体图简要分析。")
        except Exception as e:
            image_subject_summary = f"图片分析失败（主体图）：{e}"
            add_log("主体图简要分析失败。")
        try:
            if back_task:
                image_background_summary = await back_task
                add_log("完成背景图简要分析。")
        except Exception as e:
            image_background_summary = f"图片分析失败（背景图）：{e}"
            add_log("背景图简要分析失败。")
        try:
            if style_task:
                image_style_summary = await style_task
                add_log("完成风格图简要分析。")
        except Exception as e:
            image_style_summary = f"图片分析失败（风格图）：{e}"
            add_log("风格图简要分析失败。")

    # Step 2.2: Qwen72B 细分分析（元素/细节/光影/运镜/风格/导演风格）
    qwen_subject = None
    qwen_background = None
    qwen_style = None
    if any([data_subject, data_background, data_style]):
        try:
            qwen = Qwen72BPromptReverse()
            tasks = {}
            if data_subject:
                add_log("发起主体图细分分析（元素/细节/光影/运镜/风格/导演风格）…")
                tasks["subject"] = asyncio.create_task(asyncio.to_thread(qwen.analyze_and_reverse, data_subject, film_type=film_type, user_input=user_input))
            if data_background:
                add_log("发起背景图细分分析…")
                tasks["background"] = asyncio.create_task(asyncio.to_thread(qwen.analyze_and_reverse, data_background, film_type=film_type, user_input=user_input))
            if data_style:
                add_log("发起风格图细分分析…")
                tasks["style"] = asyncio.create_task(asyncio.to_thread(qwen.analyze_and_reverse, data_style, film_type=film_type, user_input=user_input))
            if "subject" in tasks:
                try:
                    qwen_subject = await tasks["subject"]
                    add_log("完成主体图细分分析。")
                except Exception as e:
                    qwen_subject = {
                        "analysis_cn": f"主体图分析失败：{e}", "analysis_en": "",
                        "elements_cn": "", "elements_en": "",
                        "details_cn": "", "details_en": "",
                        "lighting_cn": "", "lighting_en": "",
                        "camera_cn": "", "camera_en": "",
                        "style_cn": "", "style_en": "",
                        "director_style_cn": "", "director_style_en": "",
                        "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""
                    }
                    add_log("主体图细分分析失败。")
            if "background" in tasks:
                try:
                    qwen_background = await tasks["background"]
                    add_log("完成背景图细分分析。")
                except Exception as e:
                    qwen_background = {
                        "analysis_cn": f"背景图分析失败：{e}", "analysis_en": "",
                        "elements_cn": "", "elements_en": "",
                        "details_cn": "", "details_en": "",
                        "lighting_cn": "", "lighting_en": "",
                        "camera_cn": "", "camera_en": "",
                        "style_cn": "", "style_en": "",
                        "director_style_cn": "", "director_style_en": "",
                        "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""
                    }
                    add_log("背景图细分分析失败。")
            if "style" in tasks:
                try:
                    qwen_style = await tasks["style"]
                    add_log("完成风格图细分分析。")
                except Exception as e:
                    qwen_style = {
                        "analysis_cn": f"风格图分析失败：{e}", "analysis_en": "",
                        "elements_cn": "", "elements_en": "",
                        "details_cn": "", "details_en": "",
                        "lighting_cn": "", "lighting_en": "",
                        "camera_cn": "", "camera_en": "",
                        "style_cn": "", "style_en": "",
                        "director_style_cn": "", "director_style_en": "",
                        "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""
                    }
                    add_log("风格图细分分析失败。")
        except Exception:
            # Qwen 客户端初始化失败时不阻塞流程
            add_log("初始化细分分析模块失败，跳过细分分析。")
            pass

    # 汇总图像要素供 LLM 生成提示词（优先使用 Qwen 细分字段）
    def _one_line(s: str) -> str:
        import re as _re
        return _re.sub(r"\s+", " ", s or "").strip()

    combined_image_summary_parts: List[str] = []
    if qwen_subject:
        combined_image_summary_parts.append(
            _one_line(
                f"主体: 元素={qwen_subject.get('elements_cn','')}; 细节={qwen_subject.get('details_cn','')}; 光影={qwen_subject.get('lighting_cn','')}; 运镜={qwen_subject.get('camera_cn','')}; 风格={qwen_subject.get('style_cn','')}; 导演风格={qwen_subject.get('director_style_cn','')}"
            )
        )
    elif image_subject_summary:
        combined_image_summary_parts.append(_one_line(f"主体: {image_subject_summary}"))

    if qwen_background:
        combined_image_summary_parts.append(
            _one_line(
                f"背景: 元素={qwen_background.get('elements_cn','')}; 细节={qwen_background.get('details_cn','')}; 光影={qwen_background.get('lighting_cn','')}; 运镜={qwen_background.get('camera_cn','')}; 风格={qwen_background.get('style_cn','')}; 导演风格={qwen_background.get('director_style_cn','')}"
            )
        )
    elif image_background_summary:
        combined_image_summary_parts.append(_one_line(f"背景: {image_background_summary}"))

    if qwen_style:
        combined_image_summary_parts.append(
            _one_line(
                f"风格: 元素={qwen_style.get('elements_cn','')}; 细节={qwen_style.get('details_cn','')}; 光影={qwen_style.get('lighting_cn','')}; 运镜={qwen_style.get('camera_cn','')}; 风格={qwen_style.get('style_cn','')}; 导演风格={qwen_style.get('director_style_cn','')}"
            )
        )
    elif image_style_summary:
        combined_image_summary_parts.append(_one_line(f"风格: {image_style_summary}"))

    combined_image_summary: Optional[str] = ", ".join([p for p in combined_image_summary_parts if p]) if combined_image_summary_parts else None

    # Step 3: LLM generate prompts（迭代时融入图像要素）
    add_log("发起提示生成…")
    prompts = llm.generate_prompts(
        user_input=user_input,
        image_summary=combined_image_summary,
        film_type=film_type,
        top_role=top_role,
        top_desc_cn=top_desc_cn,
        top_desc_en=top_desc_en,
        log_fn=add_log,
    )
    add_log("完成提示生成。")

    # 进度百分比（同步流程，完成即 100%）
    progress_percent = 100

    # 获取统计信息
    stats = llm.get_stats()
    if vlm is not None:
        try:
            vstats = vlm.get_stats()
            stats["query_count"] += int(vstats.get("query_count", 0))
            stats["total_tokens"] += int(vstats.get("total_tokens", 0))
        except Exception:
            pass

    # 返回首页模板，并在下半部显示生成结果
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "film_type": film_type,
            "roles_error": roles_error,
            "top_role": top_role,
            "top_desc_cn": top_desc_cn,
            "top_desc_en": top_desc_en,
            "prompts": prompts,
            # 三图展示（VLM简要）
            "image_subject_summary": image_subject_summary,
            "image_background_summary": image_background_summary,
            "image_style_summary": image_style_summary,
            "image_subject_base64": image_subject_base64,
            "image_background_base64": image_background_base64,
            "image_style_base64": image_style_base64,
            # Qwen72B细分分析
            "qwen_subject": qwen_subject,
            "qwen_background": qwen_background,
            "qwen_style": qwen_style,
            # 进度日志
            "progress_logs": progress_logs,
            "progress_percent": progress_percent,
            # 统计信息
            "query_count": stats["query_count"],
            "total_tokens": stats["total_tokens"],
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok"}

# Configure network logger to print URL and elapsed time
_network_logger = logging.getLogger("network")
if not _network_logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[network] %(message)s"))
    _network_logger.addHandler(_h)
_network_logger.setLevel(logging.INFO)
_network_logger.propagate = False


@app.get("/test/qwen72b", response_class=HTMLResponse)
async def test_qwen72b_get(request: Request):
    return templates.TemplateResponse("test_qwen72b.html", {"request": request})

@app.post("/test/qwen72b", response_class=HTMLResponse)
async def test_qwen72b_post(
    request: Request,
    image_subject: UploadFile | None = File(None),
    image_background: UploadFile | None = File(None),
    image_style: UploadFile | None = File(None),
):
    subject_base64 = None
    background_base64 = None
    style_base64 = None
    qwen_subject = None
    qwen_background = None
    qwen_style = None

    def _process(file: UploadFile | None):
        if not file:
            return None, None
        if not getattr(file, "filename", "").strip():
            return None, None
        if not getattr(file, "content_type", "").startswith("image/"):
            return None, None
        return file, None

    # Initialize client once
    qwen = Qwen72BPromptReverse()

    # Subject
    if image_subject and getattr(image_subject, "filename", "").strip() and getattr(image_subject, "content_type", "").startswith("image/"):
        data = await image_subject.read()
        if data:
            subject_base64 = base64.b64encode(data).decode("ascii")
            try:
                qwen_subject = qwen.analyze_and_reverse(data, film_type=None, user_input=None)
            except Exception as e:
                qwen_subject = {"analysis_cn": f"主体图分析失败：{e}", "analysis_en": "", "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""}

    # Background
    if image_background and getattr(image_background, "filename", "").strip() and getattr(image_background, "content_type", "").startswith("image/"):
        data = await image_background.read()
        if data:
            background_base64 = base64.b64encode(data).decode("ascii")
            try:
                qwen_background = qwen.analyze_and_reverse(data, film_type=None, user_input=None)
            except Exception as e:
                qwen_background = {"analysis_cn": f"背景图分析失败：{e}", "analysis_en": "", "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""}

    # Style
    if image_style and getattr(image_style, "filename", "").strip() and getattr(image_style, "content_type", "").startswith("image/"):
        data = await image_style.read()
        if data:
            style_base64 = base64.b64encode(data).decode("ascii")
            try:
                qwen_style = qwen.analyze_and_reverse(data, film_type=None, user_input=None)
            except Exception as e:
                qwen_style = {"analysis_cn": f"风格图分析失败：{e}", "analysis_en": "", "reverse_cn": "", "reverse_en": "", "reverse_mj_en": ""}

    return templates.TemplateResponse(
        "test_qwen72b.html",
        {
            "request": request,
            "subject_base64": subject_base64,
            "background_base64": background_base64,
            "style_base64": style_base64,
            "qwen_subject": qwen_subject,
            "qwen_background": qwen_background,
            "qwen_style": qwen_style,
        },
    )

# 异步工作流作业存储（简单内存，单进程）
jobs_store: Dict[str, Any] = {}
jobs_store_lock = RLock()

def _init_job(job_id: str):
    with jobs_store_lock:
        jobs_store[job_id] = {"percent": 0, "logs": [], "result": None}

def _log(job_id: str, msg: str, percent: Optional[int] = None):
    with jobs_store_lock:
        job = jobs_store.get(job_id)
        if not job:
            return
        job["logs"].append(str(msg))
        if percent is not None:
            job["percent"] = percent

# 启动异步工作流
@app.post("/workflow/start")
async def workflow_start(
    request: Request,
    background_tasks: BackgroundTasks,
    film_type: str = Form(...),
    user_input: str = Form(...),
    image_subject: UploadFile = File(None),
    image_background: UploadFile = File(None),
    image_style: UploadFile = File(None),
):
    job_id = str(uuid.uuid4())
    _init_job(job_id)
    # 读取图片原始数据
    subj = (
        await image_subject.read()
        if image_subject
        and getattr(image_subject, "filename", "").strip()
        and getattr(image_subject, "content_type", "").startswith("image/")
        else None
    )
    back = (
        await image_background.read()
        if image_background
        and getattr(image_background, "filename", "").strip()
        and getattr(image_background, "content_type", "").startswith("image/")
        else None
    )
    sty = (
        await image_style.read()
        if image_style
        and getattr(image_style, "filename", "").strip()
        and getattr(image_style, "content_type", "").startswith("image/")
        else None
    )
    # 后台运行作业
    background_tasks.add_task(run_workflow_job, job_id, film_type, user_input, subj, back, sty)
    return JSONResponse({"job_id": job_id})

# 轮询进度
@app.get("/workflow/status/{job_id}")
async def workflow_status(job_id: str):
    with jobs_store_lock:
        job = jobs_store.get(job_id)
        if not job:
            return JSONResponse({"error": "job_not_found"}, status_code=404)
        percent = job["percent"]
        logs = list(job["logs"])  # 复制以避免并发读写问题
    return JSONResponse({"percent": percent, "logs": logs})

# 获取结果
@app.get("/workflow/result/{job_id}")
async def workflow_result(job_id: str):
    with jobs_store_lock:
        job = jobs_store.get(job_id)
        if not job or job.get("result") is None:
            return JSONResponse({"error": "result_not_ready"}, status_code=404)
        result = job["result"]
    return JSONResponse(result)

# 后台作业实现
def run_workflow_job(
    job_id: str,
    film_type: str,
    user_input: str,
    data_subject: Optional[bytes],
    data_background: Optional[bytes],
    data_style: Optional[bytes],
):
    llm = get_llm_client_from_env()
    # 重置统计信息
    llm.reset_stats()
    _log(job_id, "发起角色任务查询…", 5)
    top = llm.roles_and_responsibilities(film_type)
    _log(job_id, "接收到角色查询结果…", 15)
    top_role = str(top.get("role") or "").strip() if isinstance(top, dict) else None
    top_desc_cn = str(top.get("desc_cn") or "").strip() if isinstance(top, dict) else None
    top_desc_en = str(top.get("desc_en") or "").strip() if isinstance(top, dict) else None
    roles_error = (
        top.get("raw_error") if isinstance(top, dict) and isinstance(top.get("raw_error"), str) else None
    )

    image_subject_summary = None
    image_background_summary = None
    image_style_summary = None
    image_subject_base64 = None
    image_background_base64 = None
    image_style_base64 = None
    image_subject_mime = None
    image_background_mime = None
    image_style_mime = None
    vlm = None
    # 预先生成缩略图所需的 base64 与 mime
    def _detect_mime(data: Optional[bytes]) -> Optional[str]:
        if not data:
            return None
        b = data
        try:
            if b.startswith(b"\x89PNG\r\n\x1a\n"):
                return "image/png"
            if b.startswith(b"\xff\xd8\xff"):
                return "image/jpeg"
            if b.startswith(b"GIF87a") or b.startswith(b"GIF89a"):
                return "image/gif"
        except Exception:
            pass
        return "image/png"
    if data_subject:
        image_subject_base64 = base64.b64encode(data_subject).decode("ascii")
        image_subject_mime = _detect_mime(data_subject)
    if data_background:
        image_background_base64 = base64.b64encode(data_background).decode("ascii")
        image_background_mime = _detect_mime(data_background)
    if data_style:
        image_style_base64 = base64.b64encode(data_style).decode("ascii")
        image_style_mime = _detect_mime(data_style)

    if any([data_subject, data_background, data_style]):
        vlm = VLMClient.from_env()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {}
            if data_subject:
                _log(job_id, "发起主体图简要分析…", 25)
                futures["subject"] = ex.submit(vlm.analyze_image, data_subject, image_type="主体图")
            if data_background:
                _log(job_id, "发起背景图简要分析…", 28)
                futures["background"] = ex.submit(vlm.analyze_image, data_background, image_type="背景图")
            if data_style:
                _log(job_id, "发起风格图简要分析…", 30)
                futures["style"] = ex.submit(vlm.analyze_image, data_style, image_type="风格图")
            if "subject" in futures:
                try:
                    image_subject_summary = futures["subject"].result()
                    _log(job_id, "完成主体图简要分析。", 32)
                except Exception:
                    _log(job_id, "主体图简要分析失败。", 32)
            if "background" in futures:
                try:
                    image_background_summary = futures["background"].result()
                    _log(job_id, "完成背景图简要分析。", 34)
                except Exception:
                    _log(job_id, "背景图简要分析失败。", 34)
            if "style" in futures:
                try:
                    image_style_summary = futures["style"].result()
                    _log(job_id, "完成风格图简要分析。", 36)
                except Exception:
                    _log(job_id, "风格图简要分析失败。", 36)

    qwen_subject = None
    qwen_background = None
    qwen_style = None
    if any([data_subject, data_background, data_style]):
        try:
            qwen = Qwen72BPromptReverse()
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=3) as ex:
                futures = {}
                if data_subject:
                    _log(job_id, "发起主体图细分分析…", 40)
                    futures["subject"] = ex.submit(qwen.analyze_and_reverse, data_subject, film_type=film_type, user_input=user_input)
                if data_background:
                    _log(job_id, "发起背景图细分分析…", 45)
                    futures["background"] = ex.submit(qwen.analyze_and_reverse, data_background, film_type=film_type, user_input=user_input)
                if data_style:
                    _log(job_id, "发起风格图细分分析…", 50)
                    futures["style"] = ex.submit(qwen.analyze_and_reverse, data_style, film_type=film_type, user_input=user_input)
                if "subject" in futures:
                    try:
                        qwen_subject = futures["subject"].result()
                        _log(job_id, "完成主体图细分分析。", 55)
                    except Exception:
                        _log(job_id, "主体图细分分析失败。", 55)
                if "background" in futures:
                    try:
                        qwen_background = futures["background"].result()
                        _log(job_id, "完成背景图细分分析。", 60)
                    except Exception:
                        _log(job_id, "背景图细分分析失败。", 60)
                if "style" in futures:
                    try:
                        qwen_style = futures["style"].result()
                        _log(job_id, "完成风格图细分分析。", 65)
                    except Exception:
                        _log(job_id, "风格图细分分析失败。", 65)
        except Exception:
            _log(job_id, "初始化细分分析模块失败，跳过细分分析。", 85)

    def _one_line(s: str) -> str:
        import re as _re
        return _re.sub(r"\s+", " ", s or "").strip()

    combined_image_summary_parts: List[str] = []
    if qwen_subject:
        combined_image_summary_parts.append(
            _one_line(
                f"主体: 元素={qwen_subject.get('elements_cn','')}; 细节={qwen_subject.get('details_cn','')}; 光影={qwen_subject.get('lighting_cn','')}; 运镜={qwen_subject.get('camera_cn','')}; 风格={qwen_subject.get('style_cn','')}; 导演风格={qwen_subject.get('director_style_cn','')}"
            )
        )
    elif image_subject_summary:
        combined_image_summary_parts.append(_one_line(f"主体: {image_subject_summary}"))

    if qwen_background:
        combined_image_summary_parts.append(
            _one_line(
                f"背景: 元素={qwen_background.get('elements_cn','')}; 细节={qwen_background.get('details_cn','')}; 光影={qwen_background.get('lighting_cn','')}; 运镜={qwen_background.get('camera_cn','')}; 风格={qwen_background.get('style_cn','')}; 导演风格={qwen_background.get('director_style_cn','')}"
            )
        )
    elif image_background_summary:
        combined_image_summary_parts.append(_one_line(f"背景: {image_background_summary}"))

    if qwen_style:
        combined_image_summary_parts.append(
            _one_line(
                f"风格: 元素={qwen_style.get('elements_cn','')}; 细节={qwen_style.get('details_cn','')}; 光影={qwen_style.get('lighting_cn','')}; 运镜={qwen_style.get('camera_cn','')}; 风格={qwen_style.get('style_cn','')}; 导演风格={qwen_style.get('director_style_cn','')}"
            )
        )
    elif image_style_summary:
        combined_image_summary_parts.append(_one_line(f"风格: {image_style_summary}"))

    combined_image_summary: Optional[str] = ", ".join([p for p in combined_image_summary_parts if p]) if combined_image_summary_parts else None

    _log(job_id, "发起提示生成…", 90)
    prompts = llm.generate_prompts(
        user_input=user_input,
        image_summary=combined_image_summary,
        film_type=film_type,
        top_role=top_role,
        top_desc_cn=top_desc_cn,
        top_desc_en=top_desc_en,
        log_fn=lambda s: _log(job_id, s, None),
    )
    _log(job_id, "完成提示生成，正在封装结果…", 95)

    # 获取统计信息
    stats = llm.get_stats()
    if vlm is not None:
        try:
            vstats = vlm.get_stats()
            stats["query_count"] += int(vstats.get("query_count", 0))
            stats["total_tokens"] += int(vstats.get("total_tokens", 0))
        except Exception:
            pass

    with jobs_store_lock:
        jobs_store[job_id]["result"] = {
            "film_type": film_type,
            "roles_error": roles_error,
            "top_role": top_role,
            "top_desc_cn": top_desc_cn,
            "top_desc_en": top_desc_en,
            "prompts": prompts,
            "image_subject_summary": image_subject_summary,
            "image_background_summary": image_background_summary,
            "image_style_summary": image_style_summary,
            "image_subject_base64": image_subject_base64,
            "image_background_base64": image_background_base64,
            "image_style_base64": image_style_base64,
            "image_subject_mime": image_subject_mime,
            "image_background_mime": image_background_mime,
            "image_style_mime": image_style_mime,
            "qwen_subject": qwen_subject,
            "qwen_background": qwen_background,
            "qwen_style": qwen_style,
            # 统计信息
            "query_count": stats["query_count"],
            "total_tokens": stats["total_tokens"],
        }
    _log(job_id, "结果已生成。", 100)


@app.get("/operation", response_class=HTMLResponse)
async def operation(request: Request):
    return templates.TemplateResponse("operation.html", {"request": request})