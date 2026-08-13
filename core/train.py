# -*- coding: utf-8 -*-
"""
Qwen2-VL-2B-Instruct LoRA 微调脚本
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict

import torch
from datasets import Dataset
from modelscope import snapshot_download, AutoTokenizer
from swanlab.integration.transformers import SwanLabCallback
from swanlab import Image as SwanLabImage
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    TrainingArguments,
    Trainer,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
)
import swanlab


# ============== 配置区 ==============
MODEL_DIR = "./models/Qwen--Qwen2-VL-2B-Instruct/snapshots/master"
DATA_ROOT = "./data"
OUTPUT_DIR = "./models/Qwen2-VL-2B-LoRA-onTheWholeDataset"
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"
MAX_LENGTH = 8192
IMAGE_RESIZED_HEIGHT = 280
IMAGE_RESIZED_WIDTH = 280
# ====================================


def load_jsonl(file_path: Path) -> List[Dict]:
    """加载 jsonl 文件"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def process_func(example: Dict, processor, tokenizer) -> Dict:
    """
    将数据集中的每条记录转换为 Qwen2-VL 模型训练所需的格式

    输入格式:
    {
        "messages": [
            {"role": "user", "content": [{"text": "..."}, {"image": "0.jpg"}]},
            {"role": "assistant", "content": [{"text": "..."}]}
        ]
    }

    处理流程:
    1. 从 messages 中提取用户文本和图片文件名
    2. 根据 subset 拼接图片绝对路径（训练时根据文件名前缀判断 train/val）
    3. 使用 processor 处理成模型输入
    4. 构建 input_ids, attention_mask, labels（labels 对 prompt 部分 mask 为 -100）
    """
    input_ids, attention_mask, labels = [], [], []
    messages_data = example["messages"]

    # 提取 user 消息中的文本和图片
    user_text = ""
    image_filename = ""
    for content in messages_data[0]["content"]:
        if content.get("text") is not None:
            user_text = content["text"]
        if content.get("image") is not None:
            image_filename = content["image"]

    # 提取 assistant 消息中的文本
    assistant_text = messages_data[1]["content"][0]["text"]

    # 根据文件名判断子集 (0-2001: train, 2002-2370: val)
    try:
        img_id = int(image_filename.split(".")[0])
        subset = "train" if img_id <= 2001 else "val"
    except (ValueError, IndexError):
        # 默认为 train
        subset = "train"

    image_path = f"{DATA_ROOT}/{subset}/{image_filename}"

    # 构建 Qwen2-VL 所需的 messages 格式
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                    "resized_height": IMAGE_RESIZED_HEIGHT,
                    "resized_width": IMAGE_RESIZED_WIDTH,
                },
                {"type": "text", "text": user_text},
            ],
        }
    ]

    # 使用 chat template 获取文本
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 处理视觉信息
    image_inputs, video_inputs = process_vision_info(messages)

    # 使用 processor 处理输入
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # tensor -> list，方便后续拼接
    inputs = {key: value.tolist() for key, value in inputs.items()}
    instruction = inputs

    # 处理 response（assistant 回复）
    response = tokenizer(f"{assistant_text}", add_special_tokens=False)

    # 拼接 input_ids 和 labels（labels 对 prompt 部分 mask 为 -100）
    input_ids = (
        instruction["input_ids"][0] + response["input_ids"] + [tokenizer.pad_token_id]
    )
    attention_mask = (
        instruction["attention_mask"][0] + response["attention_mask"] + [1]
    )
    labels = (
        [-100] * len(instruction["input_ids"][0])
        + response["input_ids"]
        + [tokenizer.pad_token_id]
    )

    # mm_token_type_ids（Qwen2-VL 新版 M-RoPE 需要）：
    #   0 = 文本 token，1 = 视觉占位符 token
    # instruction 部分由 processor 生成，response + pad 位置补 0（都是文本）
    if "mm_token_type_ids" in instruction:
        mm_token_type_ids = (
            instruction["mm_token_type_ids"][0]
            + [0] * len(response["input_ids"])
            + [0]
        )
    else:
        mm_token_type_ids = [0] * len(input_ids)

    # 长度截断
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
        mm_token_type_ids = mm_token_type_ids[:MAX_LENGTH]

    # 转回 tensor
    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)
    inputs["pixel_values"] = torch.tensor(inputs["pixel_values"])
    inputs["image_grid_thw"] = torch.tensor(inputs["image_grid_thw"]).squeeze(0)
    mm_token_type_ids = torch.tensor(mm_token_type_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "pixel_values": inputs["pixel_values"],
        "image_grid_thw": inputs["image_grid_thw"],
        "mm_token_type_ids": mm_token_type_ids,
    }


class Collator:
    """
    自定义 DataCollator：

    - 文本相关字段（input_ids / attention_mask / labels）右 padding 到 batch 最长。
    - 图像相关字段（pixel_values / image_grid_thw / mm_token_type_ids）
      在 batch 维（第 0 维）上拼接成单一 tensor。
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        # datasets.map 后字段可能是 list 或 tensor，这里统一转 tensor
        def to_tensor(x):
            return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)

        features = [{k: to_tensor(v) for k, v in f.items()} for f in features]

        # 1) 用于 padding 的 token-level 字段
        max_len = max(len(f["input_ids"]) for f in features)

        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(
                torch.cat([f["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=f["input_ids"].dtype)])
            )
            attention_mask.append(
                torch.cat([f["attention_mask"], torch.zeros(pad_len, dtype=f["attention_mask"].dtype)])
            )
            labels.append(
                torch.cat([f["labels"], torch.full((pad_len,), -100, dtype=f["labels"].dtype)])
            )

        batch = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

        # 2) 图像特征：每条样本只有 1 张图（grid_thw 形状为 (3,)），
        #    拼接后需要保持 (num_images, 3) 的二维形状而非 (num_images*3,)
        if "pixel_values" in features[0]:
            batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
        if "image_grid_thw" in features[0]:
            batch["image_grid_thw"] = torch.stack([f["image_grid_thw"] for f in features], dim=0)

        # 3) mm_token_type_ids 需要 padding 到和 input_ids 等长
        if "mm_token_type_ids" in features[0]:
            mm_tti = []
            for f in features:
                pad_len = max_len - len(f["mm_token_type_ids"])
                mm_tti.append(
                    torch.cat([f["mm_token_type_ids"], torch.zeros(pad_len, dtype=f["mm_token_type_ids"].dtype)])
                )
            batch["mm_token_type_ids"] = torch.stack(mm_tti)

        return batch


def predict(messages: List[Dict], model, processor) -> str:
    """使用模型进行推理"""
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
    )
    inputs = inputs.to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_text[0]


def find_latest_checkpoint(output_dir: Path) -> str:
    """查找最新的 checkpoint"""
    if not output_dir.exists():
        return None
    checkpoints = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: int(x.name.split("-")[1]))
    return str(checkpoints[-1])


def main():
    parser = argparse.ArgumentParser(description="Qwen2-VL LoRA 微调")
    parser.add_argument("--train-jsonl", type=str, required=True, help="训练集 jsonl 文件路径")
    parser.add_argument("--val-jsonl", type=str, default=None, help="验证集 jsonl 文件路径（可选）")
    parser.add_argument("--swanlab-key", type=str, default=None, help="SwanLab API Key")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="模型输出目录")
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=4, help="每个设备的 batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--save-steps", type=int, default=100, help="保存 checkpoint 间隔")
    parser.add_argument("--logging-steps", type=int, default=10, help="日志记录间隔")
    args = parser.parse_args()

    # SwanLab 登录
    if args.swanlab_key:
        swanlab.login(api_key=args.swanlab_key)

    # 1. 下载模型（如果不存在）
    if not Path(MODEL_DIR).exists():
        print(f"下载模型到 {MODEL_DIR}...")
        model_dir = snapshot_download(
            "Qwen/Qwen2-VL-2B-Instruct",
            cache_dir="./",
            revision="master",
        )
        print(f"模型下载完成: {model_dir}")

    # 2. 加载 tokenizer 和 processor
    print("加载 tokenizer 和 processor...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, use_fast=False, trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(MODEL_DIR)

    # 3. 加载模型
    print("加载模型...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.enable_input_require_grads()

    # 4. 加载数据集
    print(f"加载训练集: {args.train_jsonl}")
    train_data = load_jsonl(Path(args.train_jsonl))
    print(f"训练集样本数: {len(train_data)}")

    if args.val_jsonl and Path(args.val_jsonl).exists():
        print(f"加载验证集: {args.val_jsonl}")
        val_data = load_jsonl(Path(args.val_jsonl))
        print(f"验证集样本数: {len(val_data)}")

    train_ds = Dataset.from_list(train_data)
    train_dataset = train_ds.map(
        lambda ex: process_func(ex, processor, tokenizer),
        remove_columns=train_ds.column_names,
    )

    # 5. 配置 LoRA
    print("配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    # 6. 配置训练参数
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=args.logging_steps,
        logging_first_step=5,
        num_train_epochs=args.epochs,
        save_steps=args.save_steps,
        learning_rate=args.lr,
        save_on_each_node=True,
        gradient_checkpointing=True,
        report_to="none",
    )

    # 7. 配置 SwanLab 回调
    swanlab_callback = SwanLabCallback(
        project="Qwen2-VL-finetune",
        experiment_name=f"{output_dir.name}",
        config={
            "model": "https://modelscope.cn/models/Qwen/Qwen2-VL-2B-Instruct",
            "dataset": "自定义朋友圈文案数据集",
            "prompt": PROMPT_TEXT,
            "train_data_number": len(train_data),
            "lora_rank": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "learning_rate": args.lr,
            "epochs": args.epochs,
        },
    )

    # 8. 配置 Trainer
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=Collator(pad_token_id=tokenizer.pad_token_id),
        callbacks=[swanlab_callback],
    )

    # 9. 训练
    print("开始训练...")
    trainer.train()

    # 10. 保存最终模型
    final_model_dir = output_dir / "final"
    trainer.save_model(str(final_model_dir))
    print(f"最终模型已保存到: {final_model_dir}")

    # 11. 测试模式（在验证集上推理）
    if val_data:
        print("\n开始验证集推理...")
        val_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            inference_mode=True,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
        )

        # 加载最新的 checkpoint
        checkpoint_id = find_latest_checkpoint(output_dir) or str(final_model_dir)
        print(f"加载 checkpoint: {checkpoint_id}")

        val_peft_model = PeftModel.from_pretrained(
            model, model_id=checkpoint_id, config=val_config
        )

        test_image_list = []
        for i, item in enumerate(val_data[:8]):  # 最多测试 8 个样本
            # 提取数据
            user_text = ""
            image_filename = ""
            for content in item["messages"][0]["content"]:
                if "text" in content:
                    user_text = content["text"]
                elif "image" in content:
                    image_filename = content["image"]

            # 确定子集
            try:
                img_id = int(image_filename.split(".")[0])
                subset = "train" if img_id <= 2001 else "val"
            except (ValueError, IndexError):
                subset = "val"

            image_path = f"{DATA_ROOT}/{subset}/{image_filename}"

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": user_text},
                ],
            }]

            try:
                response = predict(messages, val_peft_model, processor)
                print(f"\n样本 {i+1}: {image_filename}")
                print(f"生成: {response}")
                test_image_list.append(SwanLabImage(image_path, caption=response))
            except Exception as e:
                print(f"样本 {i+1} 推理失败: {e}")

        if test_image_list:
            swanlab.log({"Prediction": test_image_list})

    swanlab.finish()
    print("\n训练流程结束！")


if __name__ == "__main__":
    main()
