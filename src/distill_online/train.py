"""A2 在线蒸馏：学生自己采样，教师逐 token 打分，最小化 reverse KL。

python -m src.distill_online.train --student Qwen/Qwen3-1.7B --out outputs/online_distill
# 离线接在线：--student outputs/sft_offline/checkpoint-XXX --offset <该 checkpoint 的 gpu_hours>

为什么是 reverse KL：
  离线 SFT 等价于最小化 forward KL(p_t || p_s)，学生被逼着覆盖教师的所有可能输出，而且只在教师的轨迹上学，
  推理时一旦走到教师没走过的地方就不会了。在线蒸馏在学生自己采的序列上算 KL(p_s || p_t)，
  训练分布 = 推理分布，而且 reverse KL 是 mode-seeking 的，更适合容量小的学生。

单样本估计：对学生采到的每个 token x_t，
  A_t = log p_t(x_t) - log p_s(x_t)   （= 负的逐 token reverse KL）
  loss = -mean(A_t.detach() * log p_s(x_t))   （REINFORCE，把 A_t 当逐 token 奖励）
只需要教师给出被采样 token 的 log 概率。
学生和教师放同一张 80G 卡：学生 fp32 训练约 27G，教师 bf16 约 16G。
"""

import argparse
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common.io import append_jsonl, read_jsonl, write_json
from src.common.math_utils import build_prompts

parser = argparse.ArgumentParser()
parser.add_argument("--student", default="Qwen/Qwen3-1.7B")
parser.add_argument("--teacher", default="Qwen/Qwen3-8B")
parser.add_argument("--data", default="data/raw/train.jsonl")
parser.add_argument("--out", default="outputs/online_distill")
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-6)
parser.add_argument("--max_new_tokens", type=int, default=2048)
parser.add_argument("--save_every", type=int, default=50)
parser.add_argument("--offset", type=float, default=0.0, help="起点已经花掉的 GPU 时长")
args = parser.parse_args()

device = "cuda"
tokenizer = AutoTokenizer.from_pretrained(args.student)
tokenizer.padding_side = "left"  # 批量生成要左 padding
student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).to(device)
student.gradient_checkpointing_enable()
teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(device).eval()
optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)

questions = [r["question"] for r in read_jsonl(args.data)]
im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")


def token_logprobs(model, seq, attn, n_new):
    """返回 seq 最后 n_new 个 token 在 model 下的 log 概率 [B, n_new]。"""
    pos = (attn.cumsum(-1) - 1).clamp(min=0)  # 左 padding 下的位置编码
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # logits_to_keep：只算最后 n_new+1 个位置的 logits，省显存
        logits = model(input_ids=seq, attention_mask=attn, position_ids=pos,
                       logits_to_keep=n_new + 1).logits[:, :-1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, seq[:, -n_new:].unsqueeze(-1)).squeeze(-1)


start = time.time()
for step in range(1, args.steps + 1):
    batch = random.sample(questions, args.batch_size)
    enc = tokenizer(build_prompts(tokenizer, batch), return_tensors="pt", padding=True,
                    add_special_tokens=False).to(device)

    # 1. 学生采样（temperature=1，保证是学生的真实分布）
    student.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        seq = student.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                               max_new_tokens=args.max_new_tokens)
    student.train()

    # 2. 回答部分的 mask：保留到第一个结束符（含），之后的 padding 不算
    n_new = seq.shape[1] - enc["input_ids"].shape[1]
    new_tokens = seq[:, -n_new:]
    is_end = torch.isin(new_tokens, torch.tensor([im_end, tokenizer.pad_token_id], device=device)).long()
    mask = (is_end.cumsum(-1) - is_end) == 0
    attn = torch.cat([enc["attention_mask"], mask.long()], dim=1)

    # 3. 学生（带梯度）和教师（不带梯度）对同一序列打分
    s_logp = token_logprobs(student, seq, attn, n_new)
    with torch.no_grad():
        t_logp = token_logprobs(teacher, seq, attn, n_new)

    # 4. reverse KL 的策略梯度
    advantage = (t_logp - s_logp).detach()
    m = mask.float()
    loss = -(advantage * s_logp * m).sum() / m.sum()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()

    gpu_hours = args.offset + (time.time() - start) / 3600
    reverse_kl = (-advantage * m).sum().item() / m.sum().item()
    log = {"step": step, "loss": loss.item(), "reverse_kl": reverse_kl,
           "avg_len": m.sum(-1).mean().item(), "gpu_hours": gpu_hours}
    append_jsonl(f"{args.out}/train_log.jsonl", log)
    print(log)

    if step % args.save_every == 0:
        ckpt = f"{args.out}/step-{step}"
        student.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        write_json(f"{ckpt}/meta.json", {"gpu_hours": gpu_hours})
