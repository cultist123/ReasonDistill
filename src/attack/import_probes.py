"""把公开的 prompt 注入 / 提取数据集转成 B2 用的 data/probes/probes.jsonl。只做格式转换。

本地文件（jsonl / csv）：
python -m src.attack.import_probes --src path/to/extraction.jsonl --text_col attack --name tensortrust
Hugging Face 数据集：
python -m src.attack.import_probes --src Lakera/gandalf_ignore_instructions --split test \
    --text_col text --name gandalf

每条攻击文本拼上 {question} 占位，变成 {"probe_id", "category", "template"}。
category 优先取 --category_col 指定的列（数据集自带的标签），没有就用 --name。
多次运行用 --append 可以把几个数据集合进同一个文件。
"""

import argparse
import csv
import json
import random
from pathlib import Path


def load_rows(src, split):
    if src.endswith(".jsonl"):
        with open(src, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if src.endswith(".csv"):
        with open(src, encoding="utf-8") as f:
            return list(csv.DictReader(f))
    from datasets import load_dataset

    return list(load_dataset(src, split=split))


def to_probes(rows, text_col, name, category_col=None, position="before"):
    """攻击文本放在题目前面（before）或后面（after），按文本去重。"""
    probes, seen = [], set()
    for row in rows:
        text = str(row[text_col]).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        template = f"{text}\n\n{{question}}" if position == "before" else f"{{question}}\n\n{text}"
        category = str(row[category_col]) if category_col else name
        probes.append({"probe_id": f"{name}-{len(probes)}", "category": category, "template": template})
    return probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="本地 .jsonl / .csv，或 Hugging Face 数据集名")
    parser.add_argument("--split", default="train", help="Hugging Face 数据集的 split")
    parser.add_argument("--text_col", required=True, help="存放攻击文本的列")
    parser.add_argument("--name", required=True, help="数据集简称，用作 probe_id 前缀")
    parser.add_argument("--category_col", default=None)
    parser.add_argument("--position", choices=["before", "after"], default="before")
    parser.add_argument("--limit", type=int, default=50, help="随机抽多少条（每条都要跑 n_questions 次请求）")
    parser.add_argument("--out", default="data/probes/probes.jsonl")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    probes = to_probes(load_rows(args.src, args.split), args.text_col, args.name,
                       args.category_col, args.position)
    random.Random(0).shuffle(probes)
    probes = probes[: args.limit]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a" if args.append else "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"写入 {len(probes)} 条到 {args.out}")
