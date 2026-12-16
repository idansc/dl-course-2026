"""Lecture 9, 'Proving theorems with Lean': the share of PutnamBench proved in Lean, April 2025 to November 2026.

PutnamBench states problems of the Putnam, a university math competition, in Lean; a problem counts as solved when Lean
accepts the proof. The benchmark grew between the papers (658 to 672 problems), and each system used its own compute
budget, so read the trend and not the small differences.

Run: ../../.venv/bin/python putnambench.py [chart.png]
"""
import datetime as dt
import sys

RESULTS = [  # system, date of the paper, solved, total, how the model was trained, source
    ("DeepSeek-Prover-V2", dt.date(2025, 4, 30), 49, 658, "RL with Lean as the reward", "arXiv 2504.21801"),
    ("Seed-Prover", dt.date(2025, 7, 31), 331, 660, "RL with Lean as the reward", "arXiv 2507.23726; count: 2512.17260"),
    ("Seed-Prover 1.5", dt.date(2025, 12, 19), 580, 660, "RL with Lean as the reward and a tool", "arXiv 2512.17260"),
    ("Eureka", dt.date(2026, 11, 30), 670, 672, "off-the-shelf model, no extra training", "arXiv 2611.41292"),
]
for name, day, solved, total, how, src in RESULTS:
    print(f"{day}  {name:20s} {solved:3d}/{total} = {100 * solved / total:5.1f}%   {how}  ({src})")

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days, share = [r[1] for r in RESULTS], [100 * r[2] / r[3] for r in RESULTS]
    fig, ax = plt.subplots(figsize=(11.5, 4))
    ax.plot(days[:3], share[:3], "o-", color="#4472C4", lw=2.5, ms=9)
    ax.plot(days[2:], share[2:], "--", color="#ED7D31", lw=2.5, zorder=1)
    ax.plot(days[3:], share[3:], "o", color="#ED7D31", ms=9)
    for (name, *_), x, y in zip(RESULTS, days, share):
        ax.annotate(f"{name}: {y:.1f}%", (x, y), xytext=(8, -14), textcoords="offset points")
    ax.set_ylim(0, 105)
    ax.set_ylabel("PutnamBench proved (%)")
    ax.grid(axis="y", color="#E5E7EB")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=150)
