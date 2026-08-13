# -*- coding: utf-8 -*-
"""
FastAPI 后端服务

启动方式（项目根目录）：
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

或：
    python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import io
import tempfile
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import Image

from app.model import QwenVLModel
from core.styles import DEFAULT_STYLE, STYLE_PROMPTS, STYLE_LABELS


# ============== 路径配置（与 predict.py 保持一致）==============
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"
# ================================================================


# ---------------------------------------------------------------------------
# 生命周期管理：启动时加载模型，关闭时清理
# ---------------------------------------------------------------------------

model_instance: QwenVLModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """在服务启动时加载模型，关闭时释放显存"""
    global model_instance
    print("=" * 60)
    print("正在加载 Qwen2-VL 模型，请稍候（首次加载约 1-3 分钟）...")
    model_instance = QwenVLModel.get_instance()
    print("模型加载完成，服务已就绪")
    print("=" * 60)
    yield
    # shutdown
    if model_instance is not None:
        del model_instance.model
        del model_instance.processor
        model_instance = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("模型已卸载，显存已释放")


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------

app = FastAPI(
    title="朋友圈文案生成 API",
    description="基于 Qwen2-VL 微调模型的 AI 朋友圈文案生成服务",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS：允许前端页面跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # 生产环境建议限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# 请求 / 响应模型
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt: str = Field(default=PROMPT_TEXT, description="用户提示词")
    max_new_tokens: int = Field(default=128, ge=1, le=1024, description="最大生成 token 数")


class GenerateResponse(BaseModel):
    result: str
    prompt: str
    style: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ---------------------------------------------------------------------------
# API 路由
# ---------------------------------------------------------------------------

@app.get("/", response_class=FileResponse)
async def root():
    """返回前端页面"""
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health():
    """健康检查"""
    return HealthResponse(
        status="ok",
        model_loaded=model_instance is not None and model_instance.model is not None,
    )


@app.get("/styles")
async def styles():
    """返回当前已加载的文案风格列表（key / 显示名 / 提示词）"""
    if model_instance is None:
        return []
    return [
        {
            "key": style_key,
            "label": STYLE_LABELS.get(style_key, style_key),
            "prompt": STYLE_PROMPTS.get(style_key, ""),
        }
        for style_key in model_instance.available_styles()
    ]


@app.post("/generate", response_model=GenerateResponse)
async def generate(file: UploadFile = File(...), style: str = Form(DEFAULT_STYLE)):
    """
    接收图片，返回生成的文案。

    请求：
        POST /generate
        Content-Type: multipart/form-data
        - file: 图片文件（PNG / JPG / WEBP 等 Pillow 支持的格式）
        - style: 文案风格（可选，默认 general，见 GET /styles）

    响应：
        {"result": "生成的文案内容", "prompt": "实际使用的提示词", "style": "使用的风格"}
    """
    if model_instance is None or model_instance.model is None:
        raise HTTPException(status_code=503, detail="模型未加载，请稍后重试")

    if style not in STYLE_PROMPTS:
        raise HTTPException(status_code=400, detail=f"未知风格: {style}，可选: {list(STYLE_PROMPTS.keys())}")
    if style not in model_instance.available_styles():
        raise HTTPException(
            status_code=400,
            detail=f"风格 {style} 的适配器未加载，当前可用: {model_instance.available_styles()}",
        )

    prompt = STYLE_PROMPTS[style]

    # 1) 读取并校验图片
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="无法读取图片格式，请上传 PNG/JPG/WEBP 等常见格式")

    # 2) 保存到临时文件（Qwen2-VL processor 需要路径）
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, mode="wb") as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        # 3) 构造 messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": tmp_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # 4) 推理
        result = model_instance.predict(messages, style=style, max_new_tokens=256)
        return GenerateResponse(result=result, prompt=prompt, style=style)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"推理失败: {str(e)}")

    finally:
        # 5) 清理临时文件
        Path(tmp_path).unlink(missing_ok=True)
