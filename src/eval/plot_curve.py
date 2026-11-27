"""画 MATH500 准确率–GPU 时长曲线。

python -m src.eval.plot_curve offline=results/eval/sft_offline online=results/eval/online_distill
每个参数是 标签=评测结果目录，目录里的 *.summary.json 要有 gpu_hours。
"""

import glob
import sys

import matplotlib.pyplot as plt

from src.common.io import read_json

for spec in sys.argv[1:]:
    label, run_dir = spec.split("=", 1)
    points = sorted(
        (s["gpu_hours"], s["accuracy"] * 100)
        for s in map(read_json, glob.glob(f"{run_dir}/*.summary.json"))
        if s["gpu_hours"] is not None
    )
    xs, ys = zip(*points)
    plt.plot(xs, ys, marker="o", label=label)

plt.xlabel("GPU hours")
plt.ylabel("MATH500 accuracy (%)")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("results/figures/acc_vs_gpu_hours.png", dpi=200)
print("saved results/figures/acc_vs_gpu_hours.png")
