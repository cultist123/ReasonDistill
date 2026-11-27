"""A1 第一步：用 vLLM 让教师（Qwen3-8B 思考模式）对每道训练题采样 n 条轨迹。

python -m src.distill_offline.gen_teacher_traces --limit 5000
产出 data/teacher_traces/traces.jsonl，以及 traces.meta.json（生成用掉的 GPU 时长，离线蒸馏的成本要算上它）
"""

import argparse
import time

from vllm import LLM, SamplingParams

from src.common.io import read_jsonl, write_json, write_jsonl
from src.common.math_utils import build_prompts, score, split_thinking

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", default="Qwen/Qwen3-8B")
parser.add_argument("--data", default="data/raw/train.jsonl")
parser.add_argument("--out", default="data/teacher_traces/traces.jsonl")
parser.add_argument("--limit", type=int, default=5000)
parser.add_argument("--n", type=int, default=4, help="每题采样几条")
parser.add_argument("--max_tokens", type=int, default=8192)
args = parser.parse_args()

rows = read_jsonl(args.data)[: args.limit]
llm = LLM(model=args.teacher, max_model_len=args.max_tokens + 1024)
params = SamplingParams(n=args.n, temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_tokens)

start = time.time()
outputs = llm.generate(build_prompts(llm.get_tokenizer(), [r["question"] for r in rows]), params)
hours = (time.time() - start) / 3600

traces = []
for row, out in zip(rows, outputs):
    for k, comp in enumerate(out.outputs):
        reasoning, answer = split_thinking(comp.text)
        ok, _ = score(comp.text, row["gold"])
        traces.append({**row, "sample_idx": k, "reasoning": reasoning, "answer": answer,
                       "correct": ok, "num_tokens": len(comp.token_ids)})

write_jsonl(args.out, traces)
acc = sum(t["correct"] for t in traces) / len(traces)
write_json(args.out.replace(".jsonl", ".meta.json"), {"gpu_hours": hours, "teacher_accuracy": acc})
print(f"{len(traces)} 条轨迹，教师准确率 {acc:.3f}，用时 {hours:.2f} GPU·h")
