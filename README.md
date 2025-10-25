# prommpts_tools

提示词生成与管理系统（FastAPI + 前端模板），支持同步与异步工作流、图像简要与细分分析（含基于 Qwen72B 的提示词反推），以及针对多平台（MidJourney、即梦、可灵等）的双语提示词生成。

## 环境要求
- Python `>=3.12`
- macOS / Linux / Windows 均可运行
- 推荐使用虚拟环境（`venv` 或 `conda`）

## 快速开始
1) 克隆仓库
- SSH: `git clone git@github.com:tianfei212/prommpts_tools.git`
- HTTPS: `git clone https://github.com/tianfei212/prommpts_tools.git`

2) 创建并激活虚拟环境
- `python3 -m venv .venv`
- `source .venv/bin/activate`（Windows: `.\.venv\Scripts\activate`）

3) 安装依赖（可选扩展）
- 核心依赖：`pip install -e ./app`
- 根据需要安装可选依赖（任选其一或组合）：
  - OpenAI 视觉与文本：`pip install -e ./app[vlm-openai,llm-openai]`
  - Gemini 视觉 + OpenAI 文本：`pip install -e ./app[vlm-gemini,llm-openai]`
  - Gemini 视觉 + Anthropic 文本：`pip install -e ./app[vlm-gemini,llm-anthropic]`

提示：如果后续切换到其他供应商，只需补充安装对应的可选包并调整环境变量即可。

## 运行服务
- 开发模式（自动重载）：`uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`
- 访问：`http://localhost:8000/`
- 异步控制台页面：`http://localhost:8000/operation`
- 健康检查：`http://localhost:8000/health`

## 使用说明
- 同步工作流（页面 `/`）
  - 在首页选择或输入：`film_type`（影片类型）、`user_input`（你的需求描述）
  - 可选上传三类图片：主体图、背景图、风格图（均为 `image/*`）
  - 直接提交后页面会展示：角色识别、图像简要与细分分析，以及多平台的提示词（中英双语）

- 异步工作流（页面 `/operation`）
  - 表单与同步类似，提交后后台启动作业并返回 `job_id`
  - 前端会轮询：`/workflow/status/{job_id}` 查看进度与日志
  - 完成后到：`/workflow/result/{job_id}` 获取结果（JSON），页面会展示缩略图与提示词

- API 路由
  - `POST /workflow`：同步工作流（表单字段：`film_type`, `user_input`, `image_subject`, `image_background`, `image_style`）
  - `POST /workflow/start`：启动异步工作流（同上表单字段），返回 `{"job_id": "..."}`
  - `GET /workflow/status/{job_id}`：查看作业进度与日志
  - `GET /workflow/result/{job_id}`：获取异步结果（JSON + 相关 Base64 图像与 MIME 信息）
  - `GET /test/qwen72b` 与 `POST /test/qwen72b`：用于调试图像细分分析与提示词反推

## 环境变量与密钥配置
本项目不在代码中硬编码任何密钥，均通过环境变量加载；`.env` 文件已在 `.gitignore` 中忽略，不会被提交到 Git。

- 快速设置（推荐使用 `.env`）
```
# 选择 LLM 文本模型提供商（openai / anthropic / siliconflow）
MODEL_PROVIDER=openai

# OpenAI 文本（如选用）
OPENAI_API_KEY=sk-xxx
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1

# Anthropic 文本（如选用）
ANTHROPIC_API_KEY=sk-ant-xxx
ANTHROPIC_MODEL=claude-3-5-sonnet-latest
ANTHROPIC_BASE_URL=https://api.anthropic.com

# SiliconFlow 文本（如选用，其接口多为 OpenAI 兼容）
SILICONFLOW_API_KEY=sk-sf-xxx
SILICONFLOW_MODEL=qwen2.5-32b-instruct
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1

# 选择 VLM 视觉分析提供商（openai_vision / gemini_vision / siliconflow_vlm）
VLM_PROVIDER=gemini_vision

# OpenAI 视觉（如选用）
# 复用 OPENAI_API_KEY / OPENAI_BASE_URL 即可；模型例如：gpt-4o-mini

# Gemini 视觉（如选用）
GOOGLE_API_KEY=AIza-xxx
GEMINI_MODEL=gemini-1.5-flash
GEMINI_BASE_URL=https://generativelanguage.googleapis.com

# SiliconFlow 视觉（如选用，OpenAI 兼容）
# 复用 SILICONFLOW_API_KEY / SILICONFLOW_BASE_URL；模型示例：qwen-vl-plus
```
- 加载顺序：应用启动时会尝试读取 `.env`，并从环境变量获取上述配置。
- 安全建议：本地开发使用 `.env`，生产环境使用系统级环境变量或密钥管理服务；开启 GitHub Secret Scanning 与 Dependabot。

## 可选依赖与供应商映射
- `pip install -e ./app[vlm-openai]`：启用 OpenAI 视觉（`VLM_PROVIDER=openai_vision`）
- `pip install -e ./app[vlm-gemini]`：启用 Gemini 视觉（`VLM_PROVIDER=gemini_vision`）
- `pip install -e ./app[llm-openai]`：启用 OpenAI 文本（`MODEL_PROVIDER=openai`）
- `pip install -e ./app[llm-anthropic]`：启用 Anthropic 文本（`MODEL_PROVIDER=anthropic`）
- SiliconFlow 当前未在 `pyproject.toml` 的可选依赖中声明，如需使用请保证网络可达并按上述环境变量配置；其 HTTP 客户端基于 `httpx`，已在核心依赖中。

## 提示词配置与修改
- 配置文件位置：`app/prompts.json`
- 结构要点：
  - `llm.roles_and_responsibilities`：根据影片类型生成关键角色及职责（严格 JSON 输出）
  - `llm.generate`：双语提示词生成的身份模板、约束与输出格式（严格 JSON 输出 `{"cn": "...", "en": "..."}`）
  - `llm.generate.platform_guides`：不同平台（如 `midjourney`、`jimeng`、`keling`）的生成指导。
  - `vlm.qwen72b`：图像细分分析与反推提示词的指导、架构与输出 JSON 模式。

- 修改方式：
  1) 直接编辑 `app/prompts.json` 中的对应段落（保持 JSON 结构与字段名一致）
  2) 若要新增平台，例如 `vidu`，在 `platform_guides` 中添加：
```
"vidu": {
  "style": "电影风格",
  "guide_cn": "平台中文使用指南...",
  "guide_en": "Platform English guide..."
}
```
  3) 开发模式下 `--reload` 会自动生效；生产模式需重启服务。

- 注意事项：
  - 请严格遵守各段落的 `output_format` 与 `json_schema` 要求，避免返回非 JSON 或带代码块内容。
  - MidJourney 英文只保留必要参数 `--ar` 与 `--v` 且版本统一 `--v 6.0`。

## 常见问题
- 无法导入某供应商 SDK：请确认已安装对应可选依赖（如上所示）。
- 密钥未生效：检查 `.env` 与变量名是否正确，或在终端导出后再启动服务。
- 图片不显示或 MIME 异常：确保上传为标准 `image/*`，前端会基于后端返回的 `mime` 渲染。
- 端口占用：更换 `--port` 或关闭占用进程。

## 版本发布
- 当前已打标签：`v0.1.0`（初始功能：前端图片预览、后端 MIME 处理、字段对齐、操作模板修复 等）
- 如需自定义版本：`git tag -a vX.Y.Z -m "your message" && git push github vX.Y.Z`

## 许可与鸣谢
- 依赖开源生态（FastAPI、Uvicorn、Jinja2、httpx 等），感谢相关社区与文档贡献。
- 若在生产使用，请根据企业合规与条款选择模型与平台，并做好提示词与输出管理。