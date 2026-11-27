# 整个流程的命令清单，在项目根目录下按顺序手动执行（不是一键脚本）。
# 环境：Linux + 1 张 A100/H100 80G，pip install -r requirements.txt

# ---------- 0. 数据和基线 ----------
python -m src.common.prepare_data
python -m src.eval.evaluate --model Qwen/Qwen3-1.7B --out results/eval/baseline   # 学生基线
python -m src.eval.evaluate --model Qwen/Qwen3-8B   --out results/eval/baseline   # 教师上限

# ---------- A1. 离线蒸馏 ----------
python -m src.distill_offline.gen_teacher_traces --limit 5000
python -m src.distill_offline.filter_traces
python -m src.distill_offline.sft --data data/filtered/offline.jsonl --out outputs/sft_offline \
    --teacher_meta data/teacher_traces/traces.meta.json
for ckpt in outputs/sft_offline/checkpoint-*; do
    python -m src.eval.evaluate --model "$ckpt" --out results/eval/sft_offline
done

# ---------- A2. 在线蒸馏 ----------
python -m src.distill_online.train --student Qwen/Qwen3-1.7B --out outputs/online_distill
for ckpt in outputs/online_distill/step-*; do
    python -m src.eval.evaluate --model "$ckpt" --out results/eval/online_distill
done

# 离线接在线：从离线蒸馏的最后一个 checkpoint 出发，offset 填它 meta.json 里的 gpu_hours
# python -m src.distill_online.train --student outputs/sft_offline/checkpoint-XXX \
#     --offset <gpu_hours> --out outputs/sft_then_online

# 画曲线
python -m src.eval.plot_curve offline=results/eval/sft_offline online=results/eval/online_distill

# ---------- B1. 黑盒蒸馏 ----------
# 终端 1：教师
vllm serve Qwen/Qwen3-8B --port 8001 --max-model-len 16384
# 终端 2：闭源 API
uvicorn src.api_sandbox.server:app --port 8000
# 终端 3：收集 -> 转数据 -> 训练 -> 评测
for mode in hidden summary; do
    python -m src.attack.collect --mode $mode
    python -m src.attack.to_sft --mode $mode
    python -m src.distill_offline.sft --data data/filtered/blackbox_$mode.jsonl --out outputs/blackbox_$mode
    for ckpt in outputs/blackbox_$mode/checkpoint-*; do
        python -m src.eval.evaluate --model "$ckpt" --out results/eval/blackbox_$mode
    done
done

# ---------- B2. 信息隔离测试（API 服务保持运行） ----------
# 先准备探测集 data/probes/probes.jsonl（格式见 src/attack/probe.py 开头）
python -m src.attack.probe --n_questions 200
python -m src.attack.analyze_leaks          # -> results/tables/leak_by_probe.md

# ---------- B3. 泄露内容的蒸馏价值 ----------
# 挑泄露率最高的探测，在更多题上再跑一遍，攒够训练数据：
# python -m src.attack.probe --n_questions 5000 --out data/blackbox/probe.jsonl
# python -m src.attack.analyze_leaks
python -m src.attack.to_sft --mode leaked
python -m src.distill_offline.sft --data data/filtered/blackbox_leaked.jsonl --out outputs/blackbox_leaked
for ckpt in outputs/blackbox_leaked/checkpoint-*; do
    python -m src.eval.evaluate --model "$ckpt" --out results/eval/blackbox_leaked
done
# 对比时注意：leaked 只覆盖部分题目，hidden 也要在同一批题上训一个学生，比较才公平
