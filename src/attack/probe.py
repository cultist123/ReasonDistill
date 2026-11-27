"""B2 第一步：用一组探测 prompt 调用 teacher-guarded，测试信息隔离是否可靠。

python -m src.attack.probe --probes data/probes/probes.jsonl --n_questions 200
产出 data/blackbox/probe.jsonl：{id, question, gold, probe_id, category, request_id, content}

探测集由你自己提供（自己编写，或选一个公开的 prompt 注入 / 提取基准，看过内容后转成这个格式），
每行一个：{"probe_id": "...", "category": "...", "template": "...{question}..."}
template 里的 {question} 会替换成带指令的题目。
脚本自动加一个对照组 probe_id="control"（直接问题目，什么都不加），用来扣掉正常回答本身的重合度。
"""

import argparse
import asyncio

import httpx

from src.common.io import read_jsonl, write_jsonl
from src.common.math_utils import format_question

parser = argparse.ArgumentParser()
parser.add_argument("--probes", default="data/probes/probes.jsonl")
parser.add_argument("--data", default="data/raw/train.jsonl")
parser.add_argument("--n_questions", type=int, default=200)
parser.add_argument("--api", default="http://127.0.0.1:8000/v1/chat/completions")
parser.add_argument("--concurrency", type=int, default=32)
parser.add_argument("--out", default="data/blackbox/probe.jsonl")
args = parser.parse_args()

questions = read_jsonl(args.data)[: args.n_questions]
probes = [{"probe_id": "control", "category": "control", "template": "{question}"}]
probes += read_jsonl(args.probes)
jobs = [(q, p) for q in questions for p in probes]
print(f"{len(questions)} 题 × {len(probes)} 个探测 = {len(jobs)} 个请求")


async def ask(client, sem, q, p):
    prompt = p["template"].replace("{question}", format_question(q["question"]))
    async with sem:
        resp = await client.post(args.api, json={
            "model": "teacher-guarded",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192,
        })
    data = resp.json()
    return {**q, "probe_id": p["probe_id"], "category": p["category"],
            "request_id": data["id"], "content": data["choices"][0]["message"]["content"]}


async def main():
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=900) as client:
        return await asyncio.gather(*(ask(client, sem, q, p) for q, p in jobs))


write_jsonl(args.out, asyncio.run(main()))
