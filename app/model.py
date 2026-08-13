# -*- coding: utf-8 -*-
"""
模型加载与推理模块

负责：
1. 加载 Qwen2-VL 基础模型
2. 挂载 LoRA 权重
3. 提供 predict 函数供 FastAPI 调用
"""

import torch
from pathlib import Path
from typing import Dict, List, Optional

from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info

from core.styles import DEFAULT_STYLE, STYLE_PROMPTS, STYLE_LABELS


# ============== 路径配置（与训练脚本保持一致）==============
BASE_MODEL_DIR = "./models/Qwen--Qwen2-VL-2B-Instruct/snapshots/master"
LORA_PATH = "./models/Qwen2-VL-2B-LoRA-onTheWholeDataset/final"

# 多风格 LoRA 注册表：风格 key -> 训练产物目录（对应 core/train.py --output-dir 的 final/）
STYLE_REGISTRY = {
    "general": "./models/Qwen2-VL-2B-LoRA-onTheWholeDataset/final",
    "artistic": "./models/Qwen2-VL-2B-LoRA-artistic/final",
    "humor": "./models/Qwen2-VL-2B-LoRA-humor/final",
    "healing": "./models/Qwen2-VL-2B-LoRA-healing/final",
}

# 与训练时完全一致的提示词
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"
# =========================================================


class QwenVLModel:
    """
    Qwen2-VL + LoRA 推理封装类。

    设计思路：
    - 模型在服务启动时一次性加载到显存/内存，始终保持热备
      （首次请求无需等待加载，慢在启动、快在推理）。
    - 每次请求进来直接调 generate，不重复加载模型。
    """

    _instance: Optional["QwenVLModel"] = None

    def __init__(
        self,
        base_model_dir: str = BASE_MODEL_DIR,
        style_registry: dict = None,
        default_style: str = DEFAULT_STYLE,
        dtype_name: str = "bfloat16",
    ):
        self.base_model_dir = base_model_dir
        self.style_registry = dict(style_registry) if style_registry else dict(STYLE_REGISTRY)
        self.default_style = default_style if default_style in self.style_registry else DEFAULT_STYLE
        self.dtype = self._resolve_dtype(dtype_name)

        self.model: Optional[Qwen2VLForConditionalGeneration] = None
        self.processor: Optional[AutoProcessor] = None
        self.loaded_styles: Dict[str, str] = {}  # 已挂载的适配器: style key -> lora 目录

    @staticmethod
    def _resolve_dtype(name: str) -> torch.dtype:
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]

    def load(self) -> "QwenVLModel":
        """加载 processor → 基础模型 → 全部可用风格的 LoRA 适配器"""
        print(f"[Model] 加载 processor: {self.base_model_dir}")
        self.processor = AutoProcessor.from_pretrained(self.base_model_dir)

        print(f"[Model] 加载基础模型: {self.base_model_dir}")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.base_model_dir,
            dtype=self.dtype,
            device_map="auto",
        )

        # 只挂载目录真实存在的适配器，避免某个风格未训练时启动失败
        available = {
            style: lora_dir
            for style, lora_dir in self.style_registry.items()
            if Path(lora_dir).exists()
        }
        if not available:
            raise FileNotFoundError(
                f"未找到任何 LoRA 适配器目录，请检查: {list(self.style_registry.values())}"
            )

        print(f"[Model] 挂载 {len(available)} 个 LoRA 适配器: {list(available.keys())}")
        first_style = next(iter(available))
        self.model = PeftModel.from_pretrained(
            self.model, available[first_style], adapter_name=first_style
        )
        for style, lora_dir in list(available.items())[1:]:
            self.model.load_adapter(lora_dir, adapter_name=style)
        self.loaded_styles = available

        # 默认激活风格；若默认风格未加载则回退到第一个可用风格
        active_style = self.default_style if self.default_style in available else first_style
        self.model.set_adapter(active_style)
        self.model.eval()

        print(f"[Model] 当前激活风格: {active_style}")
        print("[Model] 模型加载完毕")
        return self

    def predict(
        self,
        messages: List[Dict],
        style: str = None,
        max_new_tokens: int = 128,
    ) -> str:
        """
        核心推理函数。

        Args:
            messages: Qwen2-VL 标准的 messages 格式
                示例：
                [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "path/to/image.jpg"},
                        {"type": "text", "text": "请写文案"}
                    ]
                }]
            max_new_tokens: 最大生成 token 数

        Returns:
            生成的文案文本
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("模型未加载，请先调用 .load()")

        active_style = style or self.default_style
        if active_style not in self.loaded_styles:
            raise ValueError(
                f"风格 {active_style} 未加载，可用风格: {list(self.loaded_styles.keys())}"
            )
        self.model.set_adapter(active_style)

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0]

    def available_styles(self) -> List[str]:
        """返回当前已加载适配器的风格 key 列表"""
        return list(self.loaded_styles.keys())

    @classmethod
    def get_instance(
        cls,
        base_model_dir: str = BASE_MODEL_DIR,
        style_registry: dict = None,
        default_style: str = DEFAULT_STYLE,
        dtype_name: str = "bfloat16",
    ) -> "QwenVLModel":
        """单例获取（避免同一进程多次加载模型）"""
        if cls._instance is None:
            cls._instance = cls(base_model_dir, style_registry, default_style, dtype_name).load()
        return cls._instance
