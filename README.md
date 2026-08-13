# Qwen2-VL 朋友圈文案生成 · LoRA 微调项目

> 基于 **Qwen2-VL-2B-Instruct** + LoRA 微调的多模态项目：根据图片自动生成有趣的朋友圈文案。
> 项目同时包含 **数据生成（GLM-4.6V）→ 训练 → 单图推理 → Web 服务** 的完整链路。
> 支持 **通用 / 文艺 / 幽默 / 治愈** 多种文案风格，Web 端可选风格，服务端按风格切换 LoRA 适配器。

---

## 目录

- [项目简介](#项目简介)
- [项目结构](#项目结构)
- [环境准备](#环境准备)
- [数据准备](#数据准备)
  - [1. 准备图片](#1-准备图片)
  - [2. 生成训练数据（可选）](#2-生成训练数据可选)
- [模型微调](#模型微调)
- [单图推理（CLI）](#单图推理cli)
- [启动 Web 服务](#启动-web-服务)
- [API 接口](#api-接口)
- [路径与提示词配置](#路径与提示词配置)
- [常见问题](#常见问题)
- [依赖说明](#依赖说明)

---

## 项目简介

本项目面向"上传一张图片 → 输出适合发朋友圈的中文短文案"这一场景，在 Qwen2-VL-2B-Instruct 基础上使用 LoRA 进行轻量化微调，并在训练前通过智谱 GLM-4.6V 视觉模型批量生成高质量（图片，文案）配对数据。

- **基座模型**：[Qwen/Qwen2-VL-2B-Instruct](https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct)（通过 ModelScope 下载）
- **微调方式**：LoRA（仅训练 attention / MLP 投影层）
- **训练框架**：HuggingFace Transformers + PEFT
- **训练可视化**：SwanLab（可选）
- **数据生成**：智谱 GLM-4.6V（`zai` SDK）
- **多风格适配**：通用 / 文艺 / 幽默 / 治愈 四个 LoRA 适配器，Web 端一键切换
- **服务框架**：FastAPI + 原生 HTML/CSS/JS 前端

> 默认提示词（各风格，训练与推理保持一致）：
> - 通用：*"请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"*
> - 文艺：*"请根据图片内容，帮我写一段文艺风格的朋友圈文案，语言优美、富有诗意和画面感，只需要生成正文，不需要注解。"*
> - 幽默：*"请根据图片内容，帮我写一段幽默风趣的朋友圈文案，可以带点自嘲和俏皮话，只需要生成正文，不需要注解。"*
> - 治愈：*"请根据图片内容，帮我写一段治愈系的朋友圈文案，温暖、抚慰人心、充满希望感，只需要生成正文，不需要注解。"*

---



## 项目结构

```
fine-tuning/
├── app/                        # Web 服务（FastAPI + 前端）
│   ├── __init__.py
│   ├── main.py                 # FastAPI 入口
│   ├── model.py                # Qwen2-VL + LoRA 推理封装（单例）
│   ├── index.html              # 前端页面
│   └── static/
│       ├── app.js              # 前端交互
│       └── style.css           # 样式
│
├── core/                       # 训练 & 离线推理
│   ├── train.py                # LoRA 微调主脚本
│   ├── predict.py              # 单张图片推理脚本
│   ├── single.py               # 单张图片生成描述（智谱 API，用于调试）
│   ├── batch.py                # 批量图片生成描述（智谱 API，构造通用训练集）
│   ├── restyle.py              # 基于 GLM-4.6V 的文本改写（生成风格化训练数据）
│   └── styles.py               # 风格配置（key / 显示名 / 提示词）
│
├── data/                       # 训练/验证图片（被 .gitignore 忽略）
│   ├── train/                  # 训练集图片，命名 0.jpg ~ 2001.jpg
│   └── val/                    # 验证集图片，命名 2002.jpg ~ 2370.jpg
│
├── models/                     # 预训练模型与 LoRA 权重（被 .gitignore 忽略）
│   ├── Qwen--Qwen2-VL-2B-Instruct/
│   ├── Qwen2-VL-2B-LoRA-onTheWholeDataset/
│   ├── Qwen2-VL-2B-LoRA-artistic/
│   ├── Qwen2-VL-2B-LoRA-humor/
│   └── Qwen2-VL-2B-LoRA-healing/
│
├── output/                     # 训练数据 .jsonl 输出（被 .gitignore 忽略）
│
├── report/                     # 训练报告（被 .gitignore 忽略）
│
├── swanlog/                    # SwanLab 运行日志（被 .gitignore 忽略）
│
├── .venv/                      # Python 虚拟环境
├── .gitignore
├── requirements.txt
└── README.md
```

> ⚠️ `data/`、`models/`、`output/`、`report/`、`swanlog/` 已加入 `.gitignore`，不会进入版本控制。

---



## 环境准备



### 1. 硬件建议

- **GPU**：推荐 ≥ 16 GB 显存（项目默认使用 bfloat16）。
- **CUDA**：建议 12.0+（基座模型权重下载链接按 `torch 2.13.0+cu126` 配置）。
- **内存**：≥ 16 GB。



### 2. 创建虚拟环境（推荐使用项目自带的 `.venv`）

```bash
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```



### 3. 安装依赖

```bash
pip install -r requirements.txt
```

> 若需要 GPU 版 PyTorch，按官方说明替换为带 CUDA 的版本（`requirements.txt` 中已默认是 `+cu126` 的 GPU 版本）。



### 4. 下载基座模型

若 `models/Qwen--Qwen2-VL-2B-Instruct/snapshots/master` 不存在，`train.py` 会通过 ModelScope 自动下载；离线场景可手动下载后放到该目录。

---



## 数据准备



### 1. 准备图片

按以下目录结构放置训练/验证集图片（jpg 格式）：

```
data/
├── train/      # 0.jpg ~ 2001.jpg   （约 2002 张）
└── val/        # 2002.jpg ~ 2370.jpg（约 369 张）
```

> 文件名编号会用作 `train/val` 划分的依据（见 `core/train.py` 中 `process_func`），因此请保持连续编号。



### 2. 生成训练数据（可选）

如果已有图文配对数据，可直接跳过本步骤。

本项目使用 **智谱 GLM-4.6V** 视觉模型为图片生成朋友圈文案，输出为 `jsonl` 文件作为训练数据。

#### 2.1 单图调试（`core/single.py`）

设置环境变量：

```bash
# Windows PowerShell
$env:ZHI_PU_API_KEY = "your_zhipu_api_key"
```

运行：

```bash
python core/single.py 0            # 测试 0.jpg
python core/single.py 2002         # 测试 2002.jpg（验证集）
```



#### 2.2 批量生成（`core/batch.py`）

```bash
# 生成训练集 0~2001 的描述
python core/batch.py --subset train --start-id 0 --count 2002 --rate-limit 0.3

# 生成验证集 2002~2370 的描述
python core/batch.py --subset val --start-id 2002 --count 369 --rate-limit 0.3
```

输出文件位于 `output/` 目录，文件名形如 `train_0TO2001.jsonl`、`val_2002TO2370.jsonl`。

#### 2.3 风格化改写（`core/restyle.py`，可选）

已有通用 jsonl 后，可用 GLM-4.6V 把文案改写成指定风格，构造多风格训练数据：

```bash
python core/restyle.py --style artistic --subset train --start-id 0 --count 2002
python core/restyle.py --style artistic --subset val --start-id 2002 --count 369
# humor / healing 同理
```

输出 `output/train_0TO2001_{style}.jsonl`、`output/val_2002TO2370_{style}.jsonl`。

---



## 模型微调

进入项目根目录运行：

```bash
python core/train.py \
    --train-jsonl ./output/train_0TO2001.jsonl \
    --val-jsonl   ./output/val_2002TO2370.jsonl \
    --swanlab-key <your_swanlab_api_key>   # 可选，用于可视化
```

支持多风格：每个风格单独训练一个 LoRA，用 `--output-dir` 区分（SwanLab 实验名自动按输出目录命名）：

```bash
python core/train.py \
    --train-jsonl ./output/train_0TO2001_artistic.jsonl \
    --val-jsonl   ./output/val_2002TO2370_artistic.jsonl \
    --output-dir  ./models/Qwen2-VL-2B-LoRA-artistic \
    --swanlab-key <your_swanlab_api_key>   # 可选
# humor / healing / general（通用）同理
```

常用参数：


| 参数                | 默认值                                           | 说明               |
| ----------------- | --------------------------------------------- | ---------------- |
| `--train-jsonl`   | （必填）                                          | 训练集 jsonl 路径     |
| `--val-jsonl`     | `None`                                        | 验证集 jsonl 路径     |
| `--output-dir`    | `./models/Qwen2-VL-2B-LoRA-onTheWholeDataset` | 模型输出目录           |
| `--lora-r`        | `64`                                          | LoRA rank        |
| `--lora-alpha`    | `16`                                          | LoRA alpha       |
| `--lora-dropout`  | `0.05`                                        | LoRA dropout     |
| `--epochs`        | `2`                                           | 训练轮数             |
| `--batch-size`    | `4`                                           | 每设备 batch size   |
| `--grad-accum`    | `4`                                           | 梯度累积步数           |
| `--lr`            | `1e-4`                                        | 学习率              |
| `--save-steps`    | `100`                                         | 保存 checkpoint 间隔 |
| `--logging-steps` | `10`                                          | 日志记录间隔           |
| `--swanlab-key`   | `None`                                        | SwanLab API Key  |


训练完成后最终模型保存在：

```
models/Qwen2-VL-2B-LoRA-onTheWholeDataset/final/
```

---



## 单图推理（CLI）

```bash
python core/predict.py --image data/train/0.jpg
python core/predict.py --image data/val/2002.jpg --max-new-tokens 256
python core/predict.py --image data/train/0.jpg --lora-path ./models/Qwen2-VL-2B-LoRA/final
```

可选参数：


| 参数                 | 默认值                                                    | 说明                                       |
| ------------------ | ------------------------------------------------------ | ---------------------------------------- |
| `--image`          | （必填）                                                   | 待推理图片路径                                  |
| `--lora-path`      | `./models/Qwen2-VL-2B-LoRA-onTheWholeDataset/final`    | LoRA 权重目录                                |
| `--base-model`     | `./models/Qwen--Qwen2-VL-2B-Instruct/snapshots/master` | 基座模型目录                                   |
| `--prompt`         | 与训练时一致                                                 | 用户提示词                                    |
| `--max-new-tokens` | `256`                                                  | 最大生成 token 数                             |
| `--dtype`          | `bfloat16`                                             | 推理精度（`bfloat16` / `float16` / `float32`） |


---



## 启动 Web 服务

在项目根目录执行：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

或：

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动后：

- 浏览器体验：[http://localhost:8000](http://localhost:8000)
- OpenAPI 文档：[http://localhost:8000/docs](http://localhost:8000/docs)

> 首次启动时模型加载大约 1 ~ 3 分钟，请耐心等待。

---



## API 接口



### `GET /`

返回前端页面 `index.html`。

### `GET /health`

健康检查：

```json
{ "status": "ok", "model_loaded": true }
```



### `POST /generate`

通过 `multipart/form-data` 上传图片，返回生成的文案。

请求：

```
POST /generate
Content-Type: multipart/form-data

- file: 图片文件（PNG / JPG / WEBP 等 Pillow 支持的格式）
- style: 文案风格（可选，默认 general，可选值见 GET /styles）
```

响应：

```json
{
  "result": "海口的天和云，连心情都跟着轻盈起来☁️",
  "prompt": "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。",
  "style": "general"
}
```

`curl` 调用示例：

```bash
curl -X POST http://localhost:8000/generate \
     -F "file=@data/train/0.jpg" \
     -F "style=humor"
```

### `GET /styles`

返回当前已加载的文案风格列表：

```json
[{ "key": "general", "label": "通用", "prompt": "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。" }]
```

---



## 路径与提示词配置

各脚本中默认的路径与提示词集中在文件顶部：


| 文件                                 | 变量                                                       | 默认值                                       |
| ---------------------------------- | -------------------------------------------------------- | ----------------------------------------- |
| `app/main.py`                      | `PROMPT_TEXT`                                            | `"请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"` |
| `app/model.py`                     | `BASE_MODEL_DIR` / `STYLE_REGISTRY` / `PROMPT_TEXT`      | 见文件                                       |
| `core/train.py`                    | `MODEL_DIR` / `DATA_ROOT` / `OUTPUT_DIR` / `PROMPT_TEXT` | 见文件                                       |
| `core/predict.py`                  | `BASE_MODEL_DIR` / `LORA_PATH` / `PROMPT_TEXT`           | 见文件                                       |
| `core/single.py` / `core/batch.py` | `PROMPT_TEXT`                                            | 智谱接口用的提示词                                 |
| `core/restyle.py`                  | `STYLE_DESCRIPTORS` / `DEFAULT_MODEL`                    | 文本改写的风格描述与模型名                             |
| `core/styles.py`                   | `STYLE_PROMPTS` / `STYLE_LABELS`                         | 风格 key / 显示名 / 训练与推理提示词                  |


> 若更换了 LoRA 路径或基座模型位置，记得同步修改 `app/model.py` 中的 `BASE_MODEL_DIR` 和 `STYLE_REGISTRY`。
