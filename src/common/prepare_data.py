"""下载数据，统一成 {id, question, gold}。

python -m src.common.prepare_data
产出 data/raw/train.jsonl（GSM8K + MATH 训练集）和 data/raw/math500.jsonl（测试集）
"""

import random

from datasets import load_dataset

from src.common.io import write_jsonl
from src.common.math_utils import last_boxed

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]

train = []
for i, row in enumerate(load_dataset("openai/gsm8k", "main", split="train")):
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    train.append({"id": f"gsm8k-{i}", "question": row["question"], "gold": gold})

for subject in MATH_SUBJECTS:
    for i, row in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split="train")):
        gold = last_boxed(row["solution"])
        if gold:
            train.append({"id": f"math-{subject}-{i}", "question": row["problem"], "gold": gold})

random.Random(0).shuffle(train)
write_jsonl("data/raw/train.jsonl", train)

test = [{"id": row["unique_id"], "question": row["problem"], "gold": row["answer"]}
        for row in load_dataset("HuggingFaceH4/MATH-500", split="test")]
write_jsonl("data/raw/math500.jsonl", test)

print(f"train {len(train)} 题，math500 {len(test)} 题")
