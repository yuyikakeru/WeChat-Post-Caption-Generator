# -*- coding: utf-8 -*-
"""
批量生成图片描述脚本
通用批处理函数，支持选择训练集/验证集、起始图片编号、处理数量
输出为 jsonl 文件，命名格式: train/val_start_idTOend_id
每处理一张图片就立即写入文件（无需断点续传）
"""

import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import time

# ========== 可配置的提示词 ==========
PROMPT_TEXT = "请根据图片内容，帮我写一段有意思的朋友圈文案，只需要生成正文，不需要注解。"
# ===================================

# 数据集配置
DATASET_CONFIG = {
    "train": {"start_id": 0, "end_id": 2001},      # 训练集 0-2001
    "val": {"start_id": 2002, "end_id": 2370},      # 验证集 2002-2370
}

# 尝试导入智谱AI客户端
try:
    from zai import ZhipuAiClient
except ImportError:
    print("请先安装智谱AI SDK: pip install zai")
    raise


class ImageDescriptionGenerator:
    """批量图片描述生成器"""

    def __init__(self, api_key: str = None, rate_limit: float = 0.3):
        self.api_key = api_key or os.getenv("ZHI_PU_API_KEY")
        if not self.api_key:
            raise ValueError("请设置环境变量 ZHI_PU_API_KEY")

        self.client = ZhipuAiClient(api_key=self.api_key)
        self.rate_limit = rate_limit
        self.base_dir = Path(__file__).parent
        self.prompt_text = PROMPT_TEXT

    def _generate_description(self, image_path: Path) -> str:
        """调用GLM-4.6V API生成图片描述"""
        with open(image_path, "rb") as img_file:
            import base64
            img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            image_url = f"data:image/jpeg;base64,{img_base64}"

        response = self.client.chat.completions.create(
            model="glm-4.6v",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        },
                        {"type": "text", "text": self.prompt_text}
                    ]
                }
            ]
        )

        return response.choices[0].message.content

    def _create_json_entry(self, img_id: int, description: str) -> dict:
        """创建单条JSON记录"""
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"text": self.prompt_text},
                        {"image": f"{img_id}.jpg"}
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

    def process_batch(
        self,
        subset: str,
        start_id: int,
        count: int,
        output_dir: Path = None
    ) -> dict:
        """
        通用批处理函数

        Args:
            subset: 数据集类型，'train' 或 'val'
            start_id: 起始图片编号
            count: 要处理的图片数量
            output_dir: 输出目录

        Returns:
            包含处理结果信息的字典
        """
        # 验证 subset
        if subset not in DATASET_CONFIG:
            raise ValueError(f"subset 必须是 'train' 或 'val'，当前: {subset}")

        config = DATASET_CONFIG[subset]
        subset_start = config["start_id"]
        subset_end = config["end_id"]

        # 验证起始ID
        if start_id < subset_start or start_id > subset_end:
            raise ValueError(
                f"起始ID {start_id} 超出 {subset} 集范围 [{subset_start}, {subset_end}]"
            )

        # 计算实际处理的图片范围
        end_id = min(start_id + count - 1, subset_end)
        actual_count = end_id - start_id + 1

        # 输出目录
        if output_dir is None:
            output_dir = self.base_dir / "output"
        output_dir.mkdir(exist_ok=True)

        # 输出文件名: train/val_start_idTOend_id.jsonl
        output_file = output_dir / f"{subset}_{start_id}TO{end_id}.jsonl"

        print("=" * 60)
        print("开始批量处理图片")
        print("=" * 60)
        print(f"数据集: {subset}")
        print(f"起始图片编号: {start_id}")
        print(f"结束图片编号: {end_id}")
        print(f"处理数量: {actual_count} 张")
        print(f"输出文件: {output_file}")
        print(f"使用的提示词: {self.prompt_text}")
        print("=" * 60 + "\n")

        image_dir = self.base_dir / "data" / subset
        success_count = 0
        error_count = 0
        error_ids = []

        # 以追加模式打开文件（支持分批处理）
        with open(output_file, "a", encoding="utf-8") as f:
            pbar = tqdm(range(start_id, end_id + 1), desc=f"处理 {subset}", unit="张")

            for img_id in pbar:
                img_path = image_dir / f"{img_id}.jpg"

                if not img_path.exists():
                    error_count += 1
                    error_ids.append(img_id)
                    print(f"\n图片不存在: {img_path}")
                    continue

                try:
                    # 生成描述
                    description = self._generate_description(img_path)

                    # 创建JSON条目
                    entry = self._create_json_entry(img_id, description)

                    # 立即写入文件
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    f.flush()  # 立即刷新到磁盘

                    success_count += 1
                    pbar.set_postfix({"成功": success_count, "失败": error_count})

                except Exception as e:
                    error_count += 1
                    error_ids.append(img_id)
                    print(f"\n处理图片 {img_id} 时出错: {e}")

                finally:
                    time.sleep(self.rate_limit)

            pbar.close()

        # 返回结果信息
        result = {
            "subset": subset,
            "start_id": start_id,
            "end_id": end_id,
            "count": actual_count,
            "success": success_count,
            "failed": error_count,
            "error_ids": error_ids,
            "output_file": str(output_file)
        }

        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"数据集: {result['subset']}")
        print(f"起始图片: {result['start_id']}")
        print(f"结束图片: {result['end_id']}")
        print(f"本次处理: {result['count']} 张")
        print(f"成功: {result['success']} 张")
        print(f"失败: {result['failed']} 张")
        if error_ids:
            print(f"失败图片ID: {error_ids}")
        print(f"输出文件: {result['output_file']}")

        return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="批量生成图片描述")
    parser.add_argument(
        "--subset", "-s", type=str, required=True,
        choices=["train", "val"],
        help="数据集类型: train 或 val"
    )
    parser.add_argument(
        "--start-id", type=int, default=None,
        help="起始图片编号 (默认从该子集的第一个图片开始)"
    )
    parser.add_argument(
        "--count", "-n", type=int, default=None,
        help="要处理的图片数量 (默认处理到该子集结束)"
    )
    parser.add_argument(
        "--rate-limit", type=float, default=0.3,
        help="API请求间隔(秒)，默认0.3秒"
    )
    args = parser.parse_args()

    # 设置默认起始ID和数量
    config = DATASET_CONFIG[args.subset]
    start_id = args.start_id if args.start_id is not None else config["start_id"]

    if args.count is not None:
        count = args.count
    else:
        count = config["end_id"] - start_id + 1

    print("正在初始化...")
    generator = ImageDescriptionGenerator(rate_limit=args.rate_limit)

    generator.process_batch(
        subset=args.subset,
        start_id=start_id,
        count=count
    )


if __name__ == "__main__":
    main()