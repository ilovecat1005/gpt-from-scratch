# plot_runs.py — 把 runs/*.csv 畫成對照圖（新舊優化器驗證 loss）。
# 用法：python3 plot_runs.py（輸出 runs/optimizer-comparison.png）

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
from matplotlib import font_manager
for candidate in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    try:
        font_manager.fontManager.addfont(candidate)
    except Exception:
        pass
plt.rcParams["font.family"] = ["Noto Serif CJK JP", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(name):
    with open(ROOT / "runs" / f"{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [int(r["step"]) for r in rows], [float(r["val_loss"]) for r in rows]


def main():
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    for prefix, label, color in (
        ("opt-adaml2", "舊寫法 Adam + L2", "#8a7f6a"),
        ("opt-adamw", "修正後 AdamW（decoupled）", "#9a3b26"),
    ):
        means = None
        steps = None
        for seed in (1, 2, 3):
            steps, vals = load(f"{prefix}-seed{seed}")
            ax.plot(steps, vals, color=color, alpha=0.35, linewidth=1)
            means = vals if means is None else [a + b for a, b in zip(means, vals)]
        means = [v / 3 for v in means]
        ax.plot(steps, means, color=color, linewidth=2.4,
                label=f"{label}（三種子平均，最終 {means[-1]:.3f}）")
    ax.axhline(6.3895, color="#4a6741", linestyle="--", linewidth=1.2,
               label="bigram 驗證 loss 6.390")
    ax.set_xlabel("訓練步數")
    ax.set_ylabel("驗證 loss")
    ax.set_title("新舊優化器對照（2 層 / 64 維 / batch 16 / block 48 / lr 2e-3）")
    ax.set_ylim(5.1, 6.9)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = ROOT / "runs" / "optimizer-comparison.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
