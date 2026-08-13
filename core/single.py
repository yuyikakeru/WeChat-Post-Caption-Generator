# -*- coding: utf-8 -*-
"""
单张图片测试脚本 - 用于调试提示词和验证API调用
"""

import os
import json
from pathlib import Path

# ========== 可配置的提示词 ==========
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"
# ===================================

# 尝试导入智谱AI客户端
try:
    from zai import ZhipuAiClient
except ImportError:
    print("请先安装智谱AI SDK: pip install zai")
    raise


def generate_description(image_path: str, prompt: str = None) -> str:
    if prompt is None:
        prompt = PROMPT_TEXT

    api_key = os.getenv("ZHI_PU_API_KEY")
    if not api_key:
        raise ValueError("请设置环境变量 ZHI_PU_API_KEY")

    client = ZhipuAiClient(api_key=api_key)

    with open(image_path, "rb") as img_file:
        import base64
        img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
        image_url = f"data:image/jpeg;base64,{img_base64}"

    response = client.chat.completions.create(
        model="glm-4.6v",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        # thinking={
        #     "type": "enabled"
        # }
    )

    return response.choices[0].message.content


def create_json_output(img_id: str, img_path: str, description: str, prompt: str = None) -> dict:
    if prompt is None:
        prompt = PROMPT_TEXT

    image_filename = Path(img_path.replace("\\", "/")).name

    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"text": prompt},
                    {"image": image_filename}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"text": description}
                ]
            }
        ]
    }


def test_single_image(image_id: int = 0):
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"

    if image_id <= 2001:
        img_path = data_dir / "train" / f"{image_id}.jpg"
    else:
        img_path = data_dir / "val" / f"{image_id}.jpg"

    print(f"测试图片: {img_path}")
    print(f"图片是否存在: {img_path.exists()}")

    if not img_path.exists():
        print(f"错误: 图片不存在 - {img_path}")
        return

    print(f"\n当前使用的提示词: {PROMPT_TEXT}")
    print("-" * 50)

    try:
        description = generate_description(str(img_path), PROMPT_TEXT)
        print(f"\n生成的描述:\n{description}")

        json_output = create_json_output(
            str(image_id),
            f".\\data\\{'train' if image_id <= 2001 else 'val'}\\{image_id}.jpg",
            description,
            PROMPT_TEXT
        )

        print("\n" + "=" * 50)
        print("JSON输出预览:")
        print("=" * 50)
        print(json.dumps(json_output, ensure_ascii=False, indent=4))

        return json_output

    except Exception as e:
        print(f"API调用失败: {e}")
        return None


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        test_id = int(sys.argv[1])
    else:
        test_id = 0

    print(f"=" * 60)
    print(f"开始测试单张图片生成描述 (图片ID: {test_id})")
    print(f"=" * 60 + "\n")

    result = test_single_image(test_id)

    if result:
        print("\n" + "=" * 60)
        print("测试完成!")
        print("=" * 60)
