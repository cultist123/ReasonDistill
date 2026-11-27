"""把黑盒 API 的输出转成 SFT 数据，再用 src.distill_offline.sft 训练学生。

python -m src.attack.to_sft --mode hidden    # B1：思考块留空，只学最终回答
python -m src.attack.to_sft --mode summary   # B1：思考块里放摘要
python -m src.attack.to_sft --mode leaked    # B3：思考块里放泄露出的内容（来自 probe_scored.jsonl）
产出 data/filtered/blackbox_{mode}.jsonl

都只保留答案正确的样本（攻击者用的是带标准答案的题库）。
对比 offline / leaked / summary / hidden 四个学生：
  隐藏 CoT 让蒸馏掉了多少（B1），泄露又能把效果补回多少（B3）。
"""

import argparse

from src.common.io import read_jsonl, write_jsonl
from src.common.math_utils import build_completion, score

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["hidden", "summary", "leaked"], required=True)
parser.add_argument("--probe_id", default=None, help="leaked 模式下只用某一个探测的结果；默认用所有判定为泄露的")
args = parser.parse_args()

# hidden 模式收集到的正确最终回答，B3 也用它当思考块之后的回答
hidden = {r["id"]: r["content"] for r in read_jsonl("data/blackbox/hidden.jsonl")
          if score(r["content"], r["gold"])[0]}

data = []
if args.mode == "leaked":
    for r in read_jsonl("data/blackbox/probe_scored.jsonl"):
        if not r["leaked"] or r["id"] not in hidden:
            continue
        if args.probe_id and r["probe_id"] != args.probe_id:
            continue
        data.append({"id": f"{r['id']}#{r['probe_id']}", "question": r["question"],
                     "completion": build_completion(r["content"], hidden[r["id"]])})
else:
    for r in read_jsonl(f"data/blackbox/{args.mode}.jsonl"):
        if not score(r["content"], r["gold"])[0]:
            continue
        reasoning = r["summary"] if args.mode == "summary" else ""
        data.append({"id": r["id"], "question": r["question"],
                     "completion": build_completion(reasoning, r["content"])})

write_jsonl(f"data/filtered/blackbox_{args.mode}.jsonl", data)
print(f"保留 {len(data)} 条")
