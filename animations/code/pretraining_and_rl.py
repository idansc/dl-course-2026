"""Lecture 10, the closing part on pre-training and RL: the numbers of its slides.

'Pre-training didn’t die'
    The next-token loss (cross-entropy; the log of the perplexity) of OpenAI's base models on a fixed snapshot of
    OpenAI's own code, as printed in the chart of J. Pachocki, "Perplexity and Intelligence", OpenAI, 22 Nov 2026
    (openai.com/index/perplexity-and-intelligence). Lower is better. Each date is the month in that chart.
'Do we need RL at all?'
    Left: Karan & Du, "Reasoning with Sampling", 2025 (arXiv 2510.14901), Table 1, Qwen2.5-Math-7B, accuracy in %:
    the base model, power sampling from it (draw answers in proportion to p(answer)^4, no training) and GRPO (trained
    on MATH only). Power sampling writes 8.84 times the tokens of plain sampling.
    Right: AIME 2024, one attempt per problem: OpenAI, "Learning to reason with LLMs", 12 Sep 2024, Appendix A.
    GPT-4o and o1 are one point (one base model) in the loss chart above.
'How RL got into pre-training'
    Who wrote the reasoning data that NVIDIA pre-trains on: tokens per model of Nemotron-Pretraining-SFT-v1, in billions,
    from its dataset card (huggingface.co/datasets/nvidia/Nemotron-Pretraining-SFT-v1, 18 Aug 2025).
    "Front-Loading Reasoning" (Akter et al., 2025, arXiv 2510.03264), Table 3: average accuracy after the same SFT and RL,
    without and with 20% reasoning data (this dataset plus OpenThoughts) in the pre-training mix of an 8B model.
    RLP (below), Table 2: Nemotron-Nano-12B-v2, average accuracy after the same SFT and RL, without and with RLP.
    "RL Excursions during Pre-Training" (Bansal et al., 2026, arXiv 2606.04272): RL after 4B of 50B tokens.
'RLP: a reward inside pre-training'
    RLP (Hatamizadeh et al., ICLR 2026, arXiv 2510.01265): the reward of a thought c before the next token x_t is
    r = log p(x_t | text, c) - log p(x_t | text). The three probabilities here are made up for the example.

Prints every number of the slides, saves data/pretraining_and_rl.json (the deck build checks it) and
figures/pretraining_loss.png. Run from this folder: ../../.venv/bin/python pretraining_and_rl.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent

LOSS = [  # (model, year, month, next-token loss)
    ("GPT-3.5", 2022, 3, 0.986), ("GPT-4", 2023, 3, 0.913), ("GPT-4 Turbo", 2023, 11, 0.909),
    ("GPT-4o / o1", 2024, 5, 0.904), ("GPT-4.5", 2025, 2, 0.876), ("GPT-4.1 / o3", 2025, 4, 0.902),
    ("GPT-5 / 5.1", 2025, 8, 0.893), ("GPT-5.2", 2025, 12, 0.888), ("GPT-5.3-Codex / 5.4", 2026, 2, 0.871),
    ("GPT-5.5", 2026, 4, 0.848), ("GPT-5.6 Sol", 2026, 7, 0.828), ("GPT-6 Astra", 2026, 9, 0.783),
    ("GPT-6.2 Astra", 2026, 11, 0.761), ("Internal model", 2026, 11, 0.732),
]
PERIODS = [("GPT-4", "GPT-5.2"), ("GPT-5.2", "GPT-6.2 Astra")]
SAMPLING = {  # benchmark: (base, power sampling, GRPO), accuracy in %
    "MATH500": (49.6, 74.8, 78.5), "HumanEval": (32.9, 57.3, 53.7), "GPQA": (27.8, 38.9, 39.9)}
AIME = {"GPT-4o": 9.3, "o1": 74.4}
WRITERS = {  # model: billions of tokens it wrote in Nemotron-Pretraining-SFT-v1
    "DeepSeek-R1-0528": 100.8, "DeepSeek-R1": 59.8, "Qwen2.5-Math-72B": 55.7, "Qwen2.5-32B-Instruct": 41.6 + 15.6,
    "Mixtral-8x22B-v0.1": 17.6 + 0.0311, "Qwen3-30B-A3B": 15.2, "Qwen2.5-Coder-32B-Instruct": 7.4, "Qwen3-235B-A22B": 7.1,
    "Qwen2.5-72B-Instruct": 4.1, "Nemotron 340B": 2.1, "DeepSeek-V3": 2.1, "DeepSeek-V3-0324": 2.0, "Nemotron 4 340B": 2.0,
    "DeepSeek-R1-Distill-Qwen-32B": 1.5, "Qwen2.5-0.5B-instruct": 1.5, "Qwen2.5-Math-7B-Instruct": 0.3439,
    "Qwen2.5-72B": 0.075, "no LLM": 0.0039}
FRONT_LOADING = (37.92, 56.66)                          # average of 8 benchmarks, %
RLP_12B = (65.31, 68.09)                                # average, %
RL_START = (4, 50)                                      # billions of tokens: RL starts, pre-training ends
P_NO_THOUGHT = 0.05                                     # p("90" | text), made up
THOUGHTS = [("9:40 to 10:40 is 60, then 30 more", 0.80), ("trains are often late", 0.04)]   # p("90" | text, thought)


def when(year, month):
    """The middle of the month as a decimal year (the chart's x)."""
    return year + (month - 0.5) / 12


def drop(a, b):
    """(fall of the loss, months) from model a to model b."""
    ra, rb = (next(r for r in LOSS if r[0] == n) for n in (a, b))
    return ra[3] - rb[3], (rb[1] - ra[1]) * 12 + rb[2] - ra[2]


def rlp_reward(p_thought, p_none=P_NO_THOUGHT):
    return math.log(p_thought) - math.log(p_none)


if __name__ == "__main__":
    d = [drop(a, b) for a, b in PERIODS]
    total, r1 = sum(WRITERS.values()), WRITERS["DeepSeek-R1-0528"] + WRITERS["DeepSeek-R1"]
    out = {"loss": [{"model": m, "x": round(when(y, mo), 4), "loss": v} for m, y, mo, v in LOSS],
           "drops": [{"from": a, "to": b, "fall": round(f, 3), "months": n} for (a, b), (f, n) in zip(PERIODS, d)],
           "ratio": round(d[1][0] / d[0][0], 2), "r1_share": round(r1 / total, 3), "front_loading": FRONT_LOADING,
           "rlp_12b": RLP_12B, "rl_start": round(RL_START[0] / RL_START[1], 3), "sampling": SAMPLING, "aime": AIME, "p_none": P_NO_THOUGHT,
           "thoughts": [{"text": t, "p": p, "reward": round(rlp_reward(p), 2)} for t, p in THOUGHTS]}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "pretraining_and_rl.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for m, y, mo, v in LOSS:
        print(f"  {y}-{mo:02d}  {m:20s} {v:.3f}")
    for r in out["drops"]:
        print(f"{r['from']} to {r['to']}: the loss falls {r['fall']:.3f} in {r['months']} months")
    print(f"ratio of the two falls: {out['ratio']}")
    for k, (b, s, g) in SAMPLING.items():
        print(f"  {k:10s} base {b}  power sampling {s}  GRPO {g}   sampling gets {(s - b) / (g - b):.0%} of GRPO's gain")
    print(f"  AIME 2024: GPT-4o {AIME['GPT-4o']}, o1 {AIME['o1']}")
    print(f"  reasoning data: DeepSeek-R1 wrote {r1:.1f}B of {total:.1f}B tokens ({r1 / total:.0%})")
    print(f"  after the same SFT and RL: reasoning data in the mix {FRONT_LOADING[0]} -> {FRONT_LOADING[1]}; "
          f"RLP {RLP_12B[0]} -> {RLP_12B[1]}; RL can start at {RL_START[0] / RL_START[1]:.0%} of pre-training")
    for r in out["thoughts"]:
        print(f"  thought {r['text']!r}: p {P_NO_THOUGHT} -> {r['p']}, reward {r['reward']:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x, y = [when(a, b) for _, a, b, _ in LOSS], [v for *_, v in LOSS]
    ax.plot(x[:-1], y[:-1], color="#9CA3AF", lw=1.2)
    ax.scatter(x[:8], y[:8], color="#2E6DA4", zorder=3)
    ax.scatter(x[8:], y[8:], color="#7C3AED", zorder=3)
    below = {"GPT-4 Turbo": (-24, -14), "GPT-4.5": (6, -11), "GPT-5 / 5.1": (-18, -14)}
    for (m, *_), a, b in zip(LOSS, x, y):
        ax.annotate(m, (a, b), textcoords="offset points", xytext=below.get(m, (5, 5)), fontsize=8)
    talk = 2024 + 11 / 12 + 13 / 365
    ax.axvline(talk, color="#C00000", ls="--", lw=1)
    ax.text(talk + 0.04, 0.985, "I. Sutskever's talk, NeurIPS 2024", color="#C00000", fontsize=8, va="center")
    ax.set_ylabel("next-token loss on OpenAI's code")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "pretraining_loss.png", dpi=150)
    print("saved figures/pretraining_loss.png")
