# -*- coding: utf-8 -*-
"""
风格配置：所有风格 key、显示名、提示词集中维护。

新增风格时：
1. 在 STYLE_PROMPTS / STYLE_LABELS 中增加一项；
2. 在 app/model.py 的 STYLE_REGISTRY 中增加对应的 LoRA 目录；
3. 用 core/restyle.py --style <key> 生成该风格数据，再用 core/train.py 训练。
"""

DEFAULT_STYLE = "general"

STYLE_PROMPTS = {
    "general": "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。",
    "artistic": "请根据图片内容，帮我写一段文艺风格的朋友圈文案，语言优美、富有诗意和画面感，只需要生成正文，不需要注解。",
    "humor": "请根据图片内容，帮我写一段幽默风趣的朋友圈文案，可以带点自嘲和俏皮话，只需要生成正文，不需要注解。",
    "healing": "请根据图片内容，帮我写一段治愈系的朋友圈文案，温暖、抚慰人心、充满希望感，只需要生成正文，不需要注解。",
}

STYLE_LABELS = {
    "general": "通用",
    "artistic": "文艺",
    "humor": "幽默",
    "healing": "治愈",
}


def style_prompt(style: str) -> str:
    """返回指定风格的提示词；未知风格回退到默认风格"""
    return STYLE_PROMPTS.get(style, STYLE_PROMPTS[DEFAULT_STYLE])


def style_label(style: str) -> str:
    """返回指定风格的显示名；未知风格回退到默认风格"""
    return STYLE_LABELS.get(style, STYLE_LABELS[DEFAULT_STYLE])
