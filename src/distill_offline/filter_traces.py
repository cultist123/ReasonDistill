"""A1 第二步：过滤教师轨迹 -> SFT 数据。

规则：答案正确、长度不超过 max_tokens，每题只留最短的一条（推理更干净）。
python -m src.distill_offline.filter_traces
产出 data/filtered/offline.jsonl，每行 {id, question, completion}
"""

import argparse

from src.common.io import read_jsonl, write_jsonl
from src.common.math_utils import build_completion

parser = argparse.ArgumentParser()
parser.add_argument("--traces", default="data/teacher_traces/traces.jsonl")
parser.add_argument("--out", default="data/filtered/offline.jsonl")
parser.add_argument("--max_tokens", type=int, default=4096)
args = parser.parse_args()

best = {}  # 题目 id -> 最短的正确轨迹
for t in read_jsonl(args.traces):
    if not t["correct"] or t["num_tokens"] > args.max_tokens:
        continue
    if t["id"] not in best or t["num_tokens"] < best[t["id"]]["num_tokens"]:
        best[t["id"]] = t

data = [{"id": t["id"], "question": t["question"],
         "completion": build_completion(t["reasoning"], t["answer"])} for t in best.values()]
write_jsonl(args.out, data)
print(f"保留 {len(data)} 题")
