# -*- coding: utf-8 -*-
"""
Qwen2-VL LoRA 微调后推理脚本

用法:
    python predict.py --image data/train/0.jpg
    python predict.py --image data/val/2002.jpg --max-new-tokens 256
    python predict.py --image data/train/0.jpg --lora-path ./models/Qwen2-VL-2B-LoRA/final
"""

import argparse
import torch
from pathlib import Path
from typing import Dict, List
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info


# ============== 路径与提示词配置 ==============
BASE_MODEL_DIR = "./models/Qwen--Qwen2-VL-2B-Instruct/snapshots/master"
LORA_PATH = "./models/Qwen2-VL-2B-LoRA-onTheWholeDataset/final"
DATA_ROOT = "./data"

# 与训练时保持完全一致的提示词；改这里相当于换场景。
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案。"
# ==============================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen2-VL LoRA 推理")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="待推理的图片路径，例如 data/train/0.jpg",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=LORA_PATH,
        help=f"LoRA 权重目录（默认: {LORA_PATH}）",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=BASE_MODEL_DIR,
        help=f"基础模型目录（默认: {BASE_MODEL_DIR}）",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=PROMPT_TEXT,
        help="用户提示词（默认使用与训练时一致的 PROMPT_TEXT）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="最大生成 token 数（默认 256）",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="推理精度（默认 bfloat16）",
    )
    return parser.parse_args()


def resolve_dtype(name: str):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def load_model(base_model_dir: str, lora_path: str, dtype: torch.dtype):
    """加载基础模型 + 挂载 LoRA 权重"""
    print(f"[1/3] 加载基础模型: {base_model_dir}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model_dir,
        dtype=dtype,
        device_map="auto",
    )

    print(f"[2/3] 挂载 LoRA 权重: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    return model


def predict(messages: List[Dict], model, processor, max_new_tokens: int = 128) -> str:
    """使用 processor 构造输入并调用 model.generate"""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    # 只保留新生成的 token，去掉 prompt 部分
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0]


def main():
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    dtype = resolve_dtype(args.dtype)

    # 1) 加载 processor（与训练时配套）
    print(f"[0/3] 加载 processor: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model)

    # 2) 加载模型 + LoRA
    model = load_model(args.base_model, args.lora_path, dtype)

    # 3) 构造 messages（与训练时格式保持一致）
    #    训练时 content 是 [{"text": ...}, {"image": ...}]
    #    推理时 Qwen2-VL processor 期望 [{"type": "text", "text": ...}, {"type": "image", "image": ...}]
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": args.prompt},
                {"type": "image", "image": str(image_path)},
            ],
        }
    ]

    # 4) 推理
    print(f"[3/3] 推理图片: {image_path}")
    response = predict(messages, model, processor, args.max_new_tokens)

    print("\n" + "=" * 60)
    print("生成结果:")
    print("=" * 60)
    print(response)
    print("=" * 60)

    return response


if __name__ == "__main__":
    main()
