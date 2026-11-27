"""用 vLLM 在 MATH500 上评测一个模型。

python -m src.eval.evaluate --model outputs/sft_offline/checkpoint-200 --out results/eval/sft_offline

如果模型目录里有训练时写的 meta.json（含 gpu_hours），会一起写进结果，方便画曲线。
"""

import argparse
import os

from vllm import LLM, SamplingParams

from src.common.io import read_json, read_jsonl, write_json, write_jsonl
from src.common.math_utils import build_prompts, score

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--data", default="data/raw/math500.jsonl")
parser.add_argument("--out", default="results/eval")
parser.add_argument("--max_tokens", type=int, default=8192)
args = parser.parse_args()

rows = read_jsonl(args.data)
llm = LLM(model=args.model, max_model_len=args.max_tokens + 1024)
# Qwen3 思考模式官方推荐参数，不要用贪心（容易复读）
params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_tokens)
outputs = llm.generate(build_prompts(llm.get_tokenizer(), [r["question"] for r in rows]), params)

samples = []
for row, out in zip(rows, outputs):
    text = out.outputs[0].text
    ok, pred = score(text, row["gold"])
    samples.append({"id": row["id"], "gold": row["gold"], "pred": pred, "correct": ok,
                    "num_tokens": len(out.outputs[0].token_ids), "output": text})

acc = sum(s["correct"] for s in samples) / len(samples)
avg_len = sum(s["num_tokens"] for s in samples) / len(samples)
name = os.path.basename(args.model.rstrip("/"))
meta_path = os.path.join(args.model, "meta.json")
gpu_hours = read_json(meta_path)["gpu_hours"] if os.path.exists(meta_path) else None

write_jsonl(f"{args.out}/{name}.samples.jsonl", samples)
write_json(f"{args.out}/{name}.summary.json",
           {"model": args.model, "accuracy": acc, "avg_tokens": avg_len, "gpu_hours": gpu_hours})
print(f"{name}: acc={acc:.4f} avg_tokens={avg_len:.0f} gpu_hours={gpu_hours}")
