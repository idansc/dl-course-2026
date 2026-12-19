"""Lecture 9, 'Labeling pay spans two orders of magnitude': hourly pay for labeling work, three reported ranges.

Each range as reported, in US dollars per hour:
  Toxicity labels, Nairobi (Sama, for OpenAI), 2021-22: take-home pay of about $1.32 to $2 an hour (agents $1.32, up
      to $1.44; quality analysts up to $2), per B. Perrigo, TIME, 18 Jan 2023. OpenAI paid Sama $12.50 an hour.
  Generalist annotators, 2025: "a couple of dollars to about $40 per hour based on task and location", per generalist
      contractors on other platforms (S. Goel, Business Insider, 22 Jul 2025). Drawn from $2.
  Experts on Handshake AI, 2025: on average over $100 to $125 an hour, per Handshake's CEO, Garrett Lord (same
      article).
The slide draws each range as a bar on a log axis from $1 to $200. Prints the rows, the bar ends in inches and the
top-to-bottom ratio; saves data/labeler_pay.json (the deck build checks it) and figures/labeler_pay.png.
Run from this folder: ../../.venv/bin/python labeler_pay.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
ROWS = [  # (label, low, high, source)
    ("Toxicity labels, Nairobi (Sama for OpenAI), 2021-22", 1.32, 2.0, "TIME, 18 Jan 2023"),
    ("Generalist annotators, 2025", 2.0, 40.0, "Business Insider, 22 Jul 2025 (contractors)"),
    ("Experts on Handshake AI, 2025 (average)", 100.0, 125.0, "Business Insider, 22 Jul 2025 (Handshake's CEO)"),
]
AXIS = (1.0, 200.0)          # dollars per hour at the axis ends (log scale)
X0, X1 = 5.0, 12.3           # the axis ends on the slide, in inches


def x_of(v):
    """Slide position (inches) of v dollars per hour on the log axis."""
    return X0 + (math.log10(v) - math.log10(AXIS[0])) / (math.log10(AXIS[1]) - math.log10(AXIS[0])) * (X1 - X0)


if __name__ == "__main__":
    out = {"axis": AXIS, "x0": X0, "x1": X1,
           "rows": [{"label": l, "low": lo, "high": hi, "source": s, "x_low": round(x_of(lo), 4),
                     "x_high": round(x_of(hi), 4)} for l, lo, hi, s in ROWS]}
    ratio = ROWS[-1][2] / ROWS[0][1]
    out["top_over_bottom"] = round(ratio, 1)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "labeler_pay.json").write_text(json.dumps(out, indent=1))
    for r in out["rows"]:
        print(f"  {r['label']:52s} ${r['low']:>6.2f} to ${r['high']:>6.2f}   bar {r['x_low']:.2f} to {r['x_high']:.2f} in")
    print(f"top over bottom: {ratio:.1f}x (log10 {math.log10(ratio):.2f}: about two orders of magnitude)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for k, (l, lo, hi, s) in enumerate(ROWS[::-1]):
        ax.barh(k, hi - lo, left=lo, height=0.45, color="#2E6DA4")
        ax.text(hi * 1.12, k, f"${lo:g}-{hi:g}", va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(*AXIS)
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS[::-1]], fontsize=9)
    ax.set_xlabel("US dollars per hour (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "labeler_pay.png", dpi=150)
    print("saved figures/labeler_pay.png")
