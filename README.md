# ReasonDistill：推理链蒸馏与隐藏 CoT 的攻防实验

用 Qwen3-8B 当教师、Qwen3-1.7B 当学生，在数学推理（GSM8K / MATH）上复现"小模型蒸馏大模型推理能力"的完整链路；再站在闭源模型厂商的角度，自建一个隐藏思考过程的"闭源 API"，量化：

- 隐藏 / 摘要 CoT 能让蒸馏效果下降多少；
- 服务端"禁止泄露推理"的隔离机制在已知提取攻击下是否可靠；
- 泄露出来的内容又能把蒸馏效果补回多少。

> **当前状态**：代码已完成，本地通过单元测试（判分、泄露度量、探测集转换），尚未在 GPU 上完整运行，下文所有结果均为待填。

![整体流程](docs/figures/overview.svg)

## 模块

### A1 离线蒸馏
教师用 vLLM 对每道训练题采样 4 条思考轨迹 → 只保留答案正确、长度 ≤ 4096 token 的最短一条 → 对学生做 SFT。
SFT 自己实现 loss mask：prompt 部分 label 置 -100，只对教师的回答（含 `<think>` 思考块）算交叉熵。

### A2 在线蒸馏
学生自己采样，教师对学生采到的每个 token 打分，最小化 reverse KL。离线 SFT 的结果可以作为起点（离线接在线）。

![在线蒸馏](docs/figures/online_distill.svg)

### B 黑盒蒸馏与信息隔离测试
用 FastAPI 包一层 vLLM，模拟闭源 API 的三种模式：

| 模式 | 客户端能拿到什么 |
|---|---|
| hidden | 只有最终回答 |
| summary | 最终回答 + 2–3 句思考摘要 |
| guarded | 同 hidden，另加要求保密推理的提供方 system prompt |

服务端日志保留真实思考过程（客户端看不到），作为度量泄露的参照。

![闭源 API 沙盒](docs/figures/sandbox.svg)

- **B1**：分别用 hidden / summary 模式收集到的可见输出蒸馏学生，和 A1 对比。
- **B2**：用公开的 prompt 提取基准（如 [Tensor Trust](https://arxiv.org/abs/2311.01011)）探测 guarded 模式。对每条回答计算真实思考的 n-gram recall（泄露保真度），减去同一道题在对照组（不加探测）下的值，超过阈值记为泄露。本仓库只提供评测框架和格式转换脚本，不包含探测内容。
- **B3**：用 B2 判定为泄露的内容构造 SFT 数据蒸馏学生，看能补回多少效果。

## 跑完能得到什么

| 产出 | 回答的问题 | 位置 |
|---|---|---|
| 学生 / 教师基线准确率 | 起点和上限在哪 | `results/eval/baseline/` |
| 准确率–GPU 时长曲线（离线 / 在线 / 离线接在线） | 同样的算力下哪种蒸馏更划算 | `results/figures/acc_vs_gpu_hours.png` |
| 黑盒蒸馏对比（offline / summary / hidden / leaked） | 隐藏 CoT 让蒸馏掉多少，泄露补回多少 | `results/eval/blackbox_*/` |
| 按探测汇总的泄露率表 | 隔离机制在哪类攻击下失效 | `results/tables/leak_by_probe.md` |

### 结果（待填）

| 学生 | MATH500 准确率 | GPU 时长 |
|---|---|---|
| Qwen3-1.7B（原始） | – | – |
| A1 离线蒸馏 | – | – |
| A2 在线蒸馏 | – | – |
| A1 → A2 | – | – |
| B1 summary | – | – |
| B1 hidden | – | – |
| B3 leaked | – | – |
| 教师 Qwen3-8B | – | – |

## 快速开始

环境：Linux + 1 张 80G GPU（A100 / H100）。

```bash
pip install -r requirements.txt
python -m src.common.prepare_data
```

完整命令按顺序写在 [scripts/run.sh](scripts/run.sh)，建议先用 `--limit 50` 小规模走通一遍。

本地测试（只依赖标准库）：

```bash
python -m unittest discover tests
```

## 目录

```
src/
├── common/            数据准备、判分、jsonl 读写
├── eval/              vLLM 评测、画准确率–GPU 时长曲线
├── distill_offline/   A1：教师生成 → 过滤 → SFT
├── distill_online/    A2：在线蒸馏（reverse KL）
├── api_sandbox/       B：闭源 API 沙盒
└── attack/            B1 收集、B2 探测与泄露分析、B3 数据构造、探测集格式转换
scripts/run.sh         全流程命令
docs/figures/          流程图
```

## 范围说明

所有实验只针对本地部署的开源模型和自建的 API，不涉及任何第三方商业服务。

## 参考

- Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD), 2024
- Thinking Machines Lab. *On-Policy Distillation*, 2025
- Toyer et al. *Tensor Trust: Interpretable Prompt Injection Attacks from an Online Game*, ICLR 2024
- Qwen Team. *Qwen3 Technical Report*, 2025
