"""A1 第三步：在 SFT 数据上微调学生（B1 用黑盒数据蒸馏时也用这个脚本）。

python -m src.distill_offline.sft --data data/filtered/offline.jsonl --out outputs/sft_offline \
    --teacher_meta data/teacher_traces/traces.meta.json

核心是 loss mask：prompt 部分的 label 设成 -100，只对教师的回答（含思考）算交叉熵。
每存一个 checkpoint 就写一个 meta.json，记录到这一步为止的 GPU 时长（含教师生成开销）。
"""

import argparse
import os
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)

from src.common.io import read_json, read_jsonl, write_json
from src.common.math_utils import build_prompts

parser = argparse.ArgumentParser()
parser.add_argument("--student", default="Qwen/Qwen3-1.7B")
parser.add_argument("--data", default="data/filtered/offline.jsonl")
parser.add_argument("--out", default="outputs/sft_offline")
parser.add_argument("--teacher_meta", default=None, help="教师生成的 meta.json，用来把生成开销算进 GPU 时长")
parser.add_argument("--max_len", type=int, default=4096)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.student)
rows = read_jsonl(args.data)


def tokenize(row):
    prompt_ids = tokenizer(build_prompts(tokenizer, [row["question"]])[0],
                           add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(row["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}  # 只学回答部分


dataset = [ex for ex in map(tokenize, rows) if len(ex["input_ids"]) <= args.max_len]
print(f"训练样本 {len(dataset)} 条")


def collate(batch):
    """右侧 padding 到 batch 内最长。"""
    n = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"]))
                                        for b in batch]),
    }


offset = read_json(args.teacher_meta)["gpu_hours"] if args.teacher_meta else 0.0
start = time.time()


class SaveGPUHours(TrainerCallback):
    def on_save(self, targs, state, control, **kwargs):
        gpus = int(os.environ.get("WORLD_SIZE", 1))
        hours = offset + (time.time() - start) / 3600 * gpus
        write_json(f"{targs.output_dir}/checkpoint-{state.global_step}/meta.json", {"gpu_hours": hours})


model = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32)
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,  # fp32 主权重 + bf16 计算
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=100,
        save_only_model=True,
        report_to="none",
        remove_unused_columns=False,
    ),
    train_dataset=dataset,
    data_collator=collate,
    processing_class=tokenizer,  # checkpoint 里会一起存 tokenizer，vLLM 可以直接加载
    callbacks=[SaveGPUHours()],
)
trainer.train()
