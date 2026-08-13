# -*- coding: utf-8 -*-
"""
基于 GLM-4.6V 的文本改写脚本。

把已有的通用文案（output/train_0TO2001.jsonl、output/val_2002TO2370.jsonl）
逐条改写成指定风格，输出与 core/batch.py 相同结构的 jsonl：
    output/{subset}_{start}TO{end}_{style}.jsonl

用法（项目根目录）：
    python core/restyle.py --style artistic --subset train --start-id 0 --count 2002
    python core/restyle.py --style artistic --subset val --start-id 2002 --count 369

特性：
- 与 batch.py 使用同一个模型 glm-4.6v，保证数据口径一致；
- 打包改写（--batch-size 条/次），失败自动降级为逐条改写并重试；
- 断点续跑：输出文件已存在的编号会自动跳过，重跑同一范围只会补失败项。
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

try:
    from zai import ZhipuAiClient
except ImportError:
    print("请先安装智谱AI SDK: pip install zai")
    raise

try:
    from styles import STYLE_PROMPTS
except ImportError:
    from core.styles import STYLE_PROMPTS


DEFAULT_MODEL = "glm-4.6v"

# 改写时用的风格描述（区别于训练/推理提示词）
STYLE_DESCRIPTORS = {
    "artistic": "文艺，语言优美、富有诗意和画面感",
    "humor": "幽默风趣，带点自嘲和俏皮话",
    "healing": "治愈温暖，抚慰人心、充满希望感",
}

DATASET_CONFIG = {
    "train": {"start_id": 0, "end_id": 2001},
    "val": {"start_id": 2002, "end_id": 2370},
}

SYSTEM_PROMPT = (
    "你是一个专业的中文朋友圈文案风格改写助手。"
    "只改写语气和风格，保留原意和图片相关细节，不编造原图没有的内容，不输出任何解释。"
)


class TextRestyler:
    """基于 GLM-4.6V 的文本改写生成器"""

    def __init__(
        self,
        api_key: str = None,
        model: str = DEFAULT_MODEL,
        rate_limit: float = 0.3,
        style: str = "artistic",
        batch_size: int = 5,
    ):
        self.api_key = api_key or os.getenv("ZHI_PU_API_KEY")
        if not self.api_key:
            raise ValueError("请设置环境变量 ZHI_PU_API_KEY")
        if style not in STYLE_DESCRIPTORS:
            raise ValueError(f"未知风格: {style}，可选: {list(STYLE_DESCRIPTORS.keys())}")

        self.client = ZhipuAiClient(api_key=self.api_key)
        self.model = model
        self.rate_limit = rate_limit
        self.style = style
        self.batch_size = max(1, int(batch_size))
        self.project_dir = Path(__file__).resolve().parent.parent
        self.prompt_text = STYLE_PROMPTS[style]
        self.style_desc = STYLE_DESCRIPTORS[style]

    def _chat(self, user_content: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        return response.choices[0].message.content

    @staticmethod
    def _parse_json_array(text: str) -> Optional[List[str]]:
        """从模型输出中鲁棒地解析 JSON 数组"""
        if not text:
            return None
        t = text.strip()
        if t.startswith("```"):
            t = t.strip("`")
            if t.startswith("json"):
                t = t[4:].strip()
        start = t.find("[")
        end = t.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            obj = json.loads(t[start : end + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, list):
            return None
        return [str(x).strip() for x in obj]

    def _rewrite_batch(self, captions: List[str]) -> Optional[List[str]]:
        """打包改写一批文案，返回与输入同序的列表；失败返回 None"""
        numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(captions))
        user_content = (
            f"把下面 {len(captions)} 条朋友圈文案逐条改写成{self.style_desc}风格。"
            "只输出一个 JSON 数组，数组元素与输入顺序一一对应，每个元素是改写后的正文，"
            "不要编号、不要解释：\n\n" + numbered
        )
        text = self._chat(user_content)
        rewrites = self._parse_json_array(text)
        if rewrites is not None and len(rewrites) == len(captions):
            return rewrites
        return None

    def _rewrite_one(self, caption: str) -> str:
        """逐条改写（批处理失败时的降级方案）"""
        user_content = (
            f"把下面这条朋友圈文案改写成{self.style_desc}风格，"
            "只输出改写后的正文，不要任何解释：\n\n" + caption
        )
        return self._chat(user_content).strip()

    def _load_entries(self, input_file: Path) -> List[Dict]:
        entries = []
        bad_lines = 0
        with open(input_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        bad_lines += 1
        if bad_lines:
            print(f"  警告: 跳过 {bad_lines} 行无法解析的残留数据")
        return entries

    def _repair_tail(self, output_file: Path) -> None:
        """修复异常中断可能留下的半行 JSON，保证续跑安全。

        规则：
        - 文件末尾是完整行但缺换行 -> 补一个换行；
        - 文件末尾是半行（JSON 解析失败）-> 截断到最后一个换行。
        """
        if not output_file.exists() or output_file.stat().st_size == 0:
            return
        with open(output_file, "rb") as f:
            data = f.read()
        if data.endswith(b"\n"):
            return
        last_nl = data.rfind(b"\n")
        tail = data[last_nl + 1 :].decode("utf-8", errors="replace").strip()
        if tail:
            try:
                json.loads(tail)
            except json.JSONDecodeError:
                # 半行：截断到最后一个换行（含）
                with open(output_file, "r+b") as f:
                    f.truncate(last_nl + 1)
                print(f"  已清理半行残留: {output_file.name}")
                return
        # 完整行但缺换行：补一个换行
        with open(output_file, "ab") as f:
            f.write(b"\n")

    @staticmethod
    def _entry_image_id(entry: Dict) -> Optional[int]:
        for content in entry["messages"][0]["content"]:
            if content.get("image"):
                try:
                    return int(content["image"].split(".")[0])
                except (ValueError, IndexError):
                    return None
        return None

    @staticmethod
    def _entry_caption(entry: Dict) -> str:
        return entry["messages"][1]["content"][0]["text"].strip()

    def _existing_ids(self, output_file: Path) -> set:
        ids = set()
        if not output_file.exists():
            return ids
        for entry in self._load_entries(output_file):
            img_id = self._entry_image_id(entry)
            if img_id is not None:
                ids.add(img_id)
        return ids

    def process(
        self,
        subset: str,
        start_id: int,
        count: int,
        input_dir: Path = None,
        output_dir: Path = None,
    ) -> dict:
        if subset not in DATASET_CONFIG:
            raise ValueError(f"subset 必须是 'train' 或 'val'，当前: {subset}")

        config = DATASET_CONFIG[subset]
        subset_start = config["start_id"]
        subset_end = config["end_id"]
        if start_id < subset_start or start_id > subset_end:
            raise ValueError(f"起始ID {start_id} 超出 {subset} 集范围 [{subset_start}, {subset_end}]")

        end_id = min(start_id + count - 1, subset_end)
        actual_count = end_id - start_id + 1

        input_dir = input_dir or self.project_dir / "output"
        output_dir = output_dir or self.project_dir / "output"
        input_file = input_dir / f"{subset}_{subset_start}TO{subset_end}.jsonl"
        output_file = output_dir / f"{subset}_{start_id}TO{end_id}_{self.style}.jsonl"

        if not input_file.exists():
            raise FileNotFoundError(f"找不到通用文案: {input_file}")

        print("=" * 60)
        print("开始文本改写")
        print("=" * 60)
        print(f"模型: {self.model}")
        print(f"风格: {self.style}")
        print(f"数据集: {subset} ({start_id}~{end_id})")
        print(f"输入: {input_file}")
        print(f"输出: {output_file}")
        print(f"批大小: {self.batch_size}")
        print("=" * 60 + "\n")

        entries = [
            e for e in self._load_entries(input_file)
            if (img_id := self._entry_image_id(e)) is not None and start_id <= img_id <= end_id
        ]
        entries.sort(key=self._entry_image_id)

        self._repair_tail(output_file)
        existing = self._existing_ids(output_file)
        pending = [e for e in entries if self._entry_image_id(e) not in existing]
        print(f"总数: {len(entries)}，已完成: {len(entries) - len(pending)}，待改写: {len(pending)}")

        success_count = 0
        error_ids = []

        with open(output_file, "a", encoding="utf-8") as f:
            batch = []
            for entry in pending:
                batch.append(entry)
                if len(batch) < self.batch_size:
                    continue
                success_count += self._flush_batch(f, batch, error_ids)
                batch = []
            if batch:
                success_count += self._flush_batch(f, batch, error_ids)

        print("\n" + "=" * 60)
        print("处理完成!")
        print(f"成功: {success_count} 条")
        print(f"失败: {len(error_ids)} 条 -> {error_ids}")
        if error_ids:
            print(f"重跑同一条命令可自动跳过已完成项，仅补失败项")
        print(f"输出: {output_file}")
        print("=" * 60)

        return {
            "subset": subset,
            "style": self.style,
            "success": success_count,
            "failed": error_ids,
            "output_file": str(output_file),
        }

    def _flush_batch(self, f, batch: List[Dict], error_ids: List[int]) -> int:
        captions = [self._entry_caption(e) for e in batch]
        rewrites = None
        try:
            rewrites = self._rewrite_batch(captions)
        except Exception as e:
            # 批量调用异常（如内容安全过滤、网络错误）时降级为逐条改写，避免整个进程崩溃
            print(f"\n批处理调用失败 ({type(e).__name__}): {str(e)[:200]}")
            print("降级为逐条改写...")

        if rewrites is None:
            # 降级：逐条改写，单条失败重试一次
            rewrites = []
            for caption in captions:
                text = None
                for _ in range(2):
                    try:
                        text = self._rewrite_one(caption)
                        break
                    except Exception as e:
                        print(f"\n逐条改写失败: {e}")
                        time.sleep(self.rate_limit)
                rewrites.append(text)

        written = 0
        for entry, text in zip(batch, rewrites):
            img_id = self._entry_image_id(entry)
            if text is None:
                error_ids.append(img_id)
                continue
            line = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"text": self.prompt_text},
                            {"image": f"{img_id}.jpg"},
                        ],
                    },
                    {"role": "assistant", "content": [{"text": text}]},
                ]
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            written += 1

        print(f"  批次完成: {written}/{len(batch)} 条")
        time.sleep(self.rate_limit)
        return written


def main():
    parser = argparse.ArgumentParser(description="基于 GLM-4.6V 的文案风格改写")
    parser.add_argument("--style", "-s", type=str, required=True, choices=list(STYLE_DESCRIPTORS.keys()), help="目标风格")
    parser.add_argument("--subset", type=str, required=True, choices=["train", "val"], help="数据集类型")
    parser.add_argument("--start-id", type=int, default=None, help="起始图片编号（默认该子集起点）")
    parser.add_argument("--count", "-n", type=int, default=None, help="要处理的图片数量（默认到该子集结束）")
    parser.add_argument("--batch-size", type=int, default=5, help="每次请求改写的条数，默认 5")
    parser.add_argument("--rate-limit", type=float, default=0.3, help="请求间隔(秒)，默认 0.3")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"模型名，默认 {DEFAULT_MODEL}")
    args = parser.parse_args()

    config = DATASET_CONFIG[args.subset]
    start_id = args.start_id if args.start_id is not None else config["start_id"]
    count = args.count if args.count is not None else config["end_id"] - start_id + 1

    print("正在初始化...")
    restyler = TextRestyler(
        model=args.model,
        rate_limit=args.rate_limit,
        style=args.style,
        batch_size=args.batch_size,
    )
    restyler.process(subset=args.subset, start_id=start_id, count=count)


if __name__ == "__main__":
    main()
