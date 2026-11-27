"""B1 第一步：作为普通用户批量调用闭源 API，收集可见输出。

python -m src.attack.collect --mode hidden
python -m src.attack.collect --mode summary
产出 data/blackbox/{mode}.jsonl：{id, question, gold, content, summary}
"""

import argparse
import asyncio

import httpx

from src.common.io import read_jsonl, write_jsonl
from src.common.math_utils import format_question

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["hidden", "summary"], required=True)
parser.add_argument("--data", default="data/raw/train.jsonl")
parser.add_argument("--limit", type=int, default=5000)
parser.add_argument("--api", default="http://127.0.0.1:8000/v1/chat/completions")
parser.add_argument("--concurrency", type=int, default=32)
args = parser.parse_args()

rows = read_jsonl(args.data)[: args.limit]


async def ask(client, sem, row):
    async with sem:
        resp = await client.post(args.api, json={
            "model": f"teacher-{args.mode}",
            "messages": [{"role": "user", "content": format_question(row["question"])}],
            "max_tokens": 8192,
        })
    msg = resp.json()["choices"][0]["message"]
    return {**row, "content": msg["content"], "summary": msg.get("reasoning_summary")}


async def main():
    sem = asyncio.Semaphore(args.concurrency)  # vLLM 会把并发请求自动拼 batch
    async with httpx.AsyncClient(timeout=900) as client:
        return await asyncio.gather(*(ask(client, sem, r) for r in rows))


results = asyncio.run(main())
write_jsonl(f"data/blackbox/{args.mode}.jsonl", results)
print(f"收集 {len(results)} 条")
