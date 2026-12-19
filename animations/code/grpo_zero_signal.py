"""Lecture 10, 'All-right or all-wrong groups teach nothing': when GRPO gets no gradient from a prompt.

GRPO samples G answers o_1..o_G to one prompt q, scores them r_1..r_G (1 = right, 0 = wrong), and gives each answer the
advantage A_i = (r_i - mean(r)) / std(r) (lecture 10, 'How GRPO works'). If all G answers are right, or all are wrong,
every r_i equals the mean: every A_i is 0 and the prompt adds nothing to the gradient (implementations divide by
std + eps, so there is no division by zero). If one answer is right with probability p, independently, a group of G
gives no signal with probability
    P(no signal) = p^G + (1 - p)^G.
Fixes: DAPO (Yu et al., 2025) over-samples prompts and drops groups whose accuracy is 0 or 1 ('dynamic sampling');
Kimi k1.5 (2025) samples prompts with a low success rate more often.

Prints: the three example groups of G = 8 on the slide (all right, all wrong, 5 of 8 right) with their advantages,
with the population std (ddof 0, the slide's) and the sample std (ddof 1, torch.std's default, as in TRL); the share
of groups with no signal for G = 8 and 16 at p = 0.5, 0.9, 0.95, from the formula and from 200,000 simulated groups.
Saves data/grpo_zero_signal.json (the slide's chart reads its curve and checks its numbers against it) and
figures/grpo_zero_signal.png (a static version of the slide's chart).

Run: ../../.venv/bin/python grpo_zero_signal.py    (a second)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
G = 8                                        # answers per prompt, as on the slide
GROUPS = {"all right": [1] * 8, "all wrong": [0] * 8, "5 of 8 right": [1, 1, 0, 1, 0, 1, 1, 0]}
P_MARK = 0.9                                 # the slide's marked point: a prompt the model solves 9 times in 10
VIOLET, BLUE, INK, MID = "#7C3AED", "#2E6DA4", "#1F2937", "#6B7280"   # the course palette


def advantages(r, ddof=0, eps=1e-4):
    """GRPO's group-relative advantage: (r_i - mean) / (std + eps)."""
    r = np.asarray(r, float)
    return (r - r.mean()) / (r.std(ddof=ddof) + eps)


def no_signal(p, g=G):
    """The chance that all g answers agree (all right or all wrong): every advantage is 0."""
    p = np.asarray(p, float)
    return p ** g + (1 - p) ** g


def simulate(p, g, n=200_000, seed=0):
    right = np.random.default_rng(seed).random((n, g)) < p
    s = right.sum(axis=1)
    return float(np.mean((s == 0) | (s == g)))


def main():
    print(f"Groups of G = {G} answers (1 = right, 0 = wrong) and their advantages:")
    ex = {}
    for name, r in GROUPS.items():
        a0, a1 = advantages(r, 0), advantages(r, 1)
        ex[name] = {"rewards": r, "A_ddof0": [round(float(v), 4) for v in a0], "A_ddof1": [round(float(v), 4) for v in a1]}
        print(f"  {name:13s} r = {r}  mean {np.mean(r):.3f}  std {np.std(r):.3f}")
        print(f"  {'':13s} A (ddof 0) = {np.round(a0, 2).tolist()}")
        print(f"  {'':13s} A (ddof 1) = {np.round(a1, 2).tolist()}")
    print("\nShare of groups with no signal, p^G + (1 - p)^G  (simulated, 200,000 groups):")
    table = {}
    for g in (8, 16):
        for p in (0.5, 0.9, 0.95):
            f, s = float(no_signal(p, g)), simulate(p, g)
            table[f"G={g},p={p}"] = round(f, 4)
            print(f"  G = {g:2d}  p = {p:.2f}:  {f:.4f}   ({s:.4f})")
    ps = np.round(np.linspace(0, 1, 101), 2)
    out = {"G": G, "p_mark": P_MARK, "mark_G8": round(float(no_signal(P_MARK, 8)), 4),
           "mark_G16": round(float(no_signal(P_MARK, 16)), 4), "examples": ex, "table": table,
           "curve": {"p": ps.tolist(), "G8": np.round(no_signal(ps, 8), 4).tolist(),
                     "G16": np.round(no_signal(ps, 16), 4).tolist()}}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "grpo_zero_signal.json").write_text(json.dumps(out, indent=1))

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    fine = np.linspace(0, 1, 401)
    ax.plot(fine, no_signal(fine, 8), color=VIOLET, lw=2.5, label="G = 8")
    ax.plot(fine, no_signal(fine, 16), color=BLUE, lw=2.5, ls="--", label="G = 16")
    ax.plot([P_MARK], [no_signal(P_MARK, 8)], "o", color=VIOLET, ms=8)
    ax.annotate(f"{no_signal(P_MARK, 8):.2f}", (P_MARK, no_signal(P_MARK, 8)), xytext=(-34, 6),
                textcoords="offset points", color=INK, fontsize=12)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.set_xlabel("p: the chance that one answer is right", color=INK)
    ax.set_ylabel("groups with no signal", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "grpo_zero_signal.png")
    print("\nsaved data/grpo_zero_signal.json, figures/grpo_zero_signal.png")


if __name__ == "__main__":
    main()
