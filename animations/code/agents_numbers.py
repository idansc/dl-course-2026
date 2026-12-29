"""Lecture 11: the other numbers of the slides, each with where it was read, and the arithmetic behind three of them.

'Which calls help?', 'A small model with a calculator'
    Toolformer (Schick et al., 2023, arXiv 2302.04761), Table 10 and Table 4 (accuracy in %; GPT-J has 6.7B parameters).
'Same model, better tools', 'The window fills up', 'For code, grep'
    SWE-agent (Yang et al., 2024, arXiv 2405.15793), GPT-4 Turbo: Table 1 and Table 3, % of issues solved.
'Too many tools'
    Anthropic, "Introducing advanced tool use", 24 Nov 2025: 58 tools of 5 servers take about 55,000 tokens; accuracy on an
    internal evaluation with every tool in the prompt, and with a tool that searches for tools.
'New index, no new training'
    RAG (Lewis et al., 2020, arXiv 2005.11401), Sec. 4.5: who leads each of 82 countries, Wikipedia of Dec 2016 / Dec 2018.
'Hard negatives matter'
    DPR (Karpukhin et al., 2020, arXiv 2004.04906), Table 3: is the answer in the top 5 passages? Natural Questions, dev.
'More runs, a better agent'
    SWE-smith (Yang et al., 2025, arXiv 2504.21798), Fig. 1 and Table 3: Qwen 2.5 Coder 32B on SWE-bench Verified.
'Don't train on the tool's words', 'One search, or many?'
    Search-R1 (Jin et al., 2025, arXiv 2503.09516), Tables 4 and 2: exact match, average of 7 question sets, Qwen2.5-7B, PPO.
'Reading the thoughts'
    Baker et al. (OpenAI), 2025, arXiv 2503.11926, Table 1: share of hacks caught by a GPT-4o monitor.
'From 4% to 79% in two years'
    swebench.com, SWE-bench Verified (500 issues), read on 29 Dec 2026: the best score so far at each date.
'Then the benchmark broke'
    OpenAI, "Why we no longer evaluate SWE-bench Verified", 23 Feb 2026: 138 of the 500 audited, 59.4% flawed.
'Same model, another harness'
    Terminal-Bench 2.0 (Merrill et al., 2026, arXiv 2601.11868), Table 2: % of 89 tasks solved.
'How long a task?', 'Half of the time is not enough'
    METR, metr.org/time-horizons, data file benchmark_results_1_1.yaml, read on 29 Dec 2026, in minutes. A horizon of 60 at
    50% means: on tasks that take a skilled person an hour, the agent is predicted to succeed half of the time.
'Small errors add up'
    If every step is right with probability p and nothing is ever repaired, n steps are all right with probability p ** n.
'The same task, eight times'
    tau-bench (Yao et al., 2024, arXiv 2406.12045), Table 2 and Fig. 4.
'Using a computer like we do'
    OSWorld (Xie et al., 2024, arXiv 2404.07972): people 72.36%, the best model of 2024 12.24% (369 tasks).
    OpenAI, "Introducing GPT-5.4", 5 Mar 2026: 75.0% on OSWorld-Verified, GPT-5.2 47.3%.

Saves data/agents_numbers.json; the deck build reads it. Run from this folder: ../../.venv/bin/python agents_numbers.py
"""
import json
import math
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent

TOOLFORMER = {"sets": ["ASDiv", "SVAMP", "MAWPS"], "GPT-J, 6.7B": [7.5, 5.2, 9.9], "GPT-3, 175B": [14.0, 10.0, 19.8],
              "Toolformer, 6.7B": [40.4, 29.4, 44.0]}
SWE_AGENT = {"full test set (2,294)": {"RAG": 1.31, "SWE-agent": 12.47},
             "Lite (300)": {"RAG": 2.67, "shell only": 11.0, "SWE-agent": 18.0},
             "Lite, edit tool": {"none": 10.3, "edit": 15.0, "edit, syntax checked": 18.0},
             "Lite, history": {"everything": 15.0, "last 5 results": 18.0}}
TOOL_SEARCH = {"tokens": 55000, "tools": 58, "Opus 4": [49.0, 74.0], "Opus 4.5": [79.5, 88.1]}
RAG_SWAP = {"2016 leaders": {"2016 index": 70, "2018 index": 12}, "2018 leaders": {"2016 index": 4, "2018 index": 68}}
DPR_NEG = {"7 random": 51.1, "127 random": 55.8, "127 random + BM25's": 65.8}
SWE_SMITH = {"runs": [100, 400, 1600, 5016], "solved": [14.3, 27.8, 33.4, 40.2], "before": 6.8}
SEARCH_R1 = {"answer directly": 0.181, "RAG, one search": 0.304, "RL without search": 0.276, "Search-R1": 0.431,
             "loss on the tool's words too": 0.343}
MONITOR = {"actions only": 60, "thoughts too": 95}
SWE_VERIFIED = [  # (year, month, day, best % so far, system)
    (2023, 10, 10, 4.4, "RAG + Claude 2"), (2024, 4, 2, 22.4, "SWE-agent + GPT-4"), (2024, 10, 22, 49.0, "Claude 3.5 Sonnet"),
    (2024, 10, 29, 53.0, "OpenHands"), (2024, 12, 21, 62.2, ""), (2025, 3, 16, 65.4, "Augment"), (2025, 4, 30, 70.0, ""),
    (2025, 5, 22, 73.2, "Claude 4 Opus"), (2025, 6, 12, 75.2, ""), (2025, 8, 4, 76.8, ""), (2025, 9, 28, 78.8, ""),
    (2025, 12, 5, 79.2, "Sonar + Claude 4.5 Opus")]
AUDIT = {"problems": 500, "audited": 138, "flawed share": 0.594}
TBENCH = {"GPT-5": {"Mini-SWE-Agent": 33.9, "Terminus 2": 35.2, "OpenHands": 41.5, "Codex CLI": 49.6},
          "Claude Opus 4.5": {"OpenHands": 51.9, "Claude Code": 52.1, "Terminus 2": 57.8}}
METR = [  # (model, release date, 50% horizon, 80% horizon) of each new record, minutes
    ("GPT-2", (2019, 2, 14), 0.053778, 0.0128), ("GPT-3", (2020, 5, 28), 0.144057, 0.056238),
    ("GPT-3.5", (2022, 3, 15), 0.599247, 0.25538), ("GPT-4", (2023, 3, 14), 3.987428, 0.889561),
    ("GPT-4o", (2024, 5, 13), 6.991195, 1.267009), ("Claude 3.5 Sonnet", (2024, 6, 20), 11.395377, 1.671757),
    ("o1-preview", (2024, 9, 12), 20.326586, 4.420545), ("o1", (2024, 12, 5), 38.831588, 7.090121),
    ("Claude 3.7 Sonnet", (2025, 2, 24), 60.388937, 12.09179), ("o3", (2025, 4, 16), 119.732634, 29.981603),
    ("GPT-5", (2025, 8, 7), 203.012577, 38.312431), ("Gemini 3 Pro", (2025, 11, 18), 224.325884, 54.142849),
    ("Claude Opus 4.5", (2025, 11, 24), 292.994594, 49.430584), ("GPT-5.2", (2025, 12, 11), 352.249302, 66.002649),
    ("Claude Opus 4.6", (2026, 2, 5), 718.80683, 69.874587)]
METR_DOUBLING = {"days since 2023": 128.744, "ci": [104.428, 158.012]}
TAU = {"gpt-4o, retail": {"pass^1": 61.2, "pass^8": 25.0}}         # the paper gives pass^8 as "< 25%" and "about 25%"
OSWORLD = {"people": 72.36, "best model, 2024": 12.24, "GPT-5.2, 2025": 47.3, "GPT-5.4, 2026": 75.0}


def all_right(p, n):
    return p ** n


def doubling_days(rows, since):
    """Least squares of log2(horizon) on time over the records since a date: days per doubling."""
    pts = [((date(*d) - date(2023, 1, 1)).days, math.log2(h)) for _, d, h, _ in rows if date(*d) >= since]
    mx, my = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return 1 / slope


if __name__ == "__main__":
    print("small errors add up: all n steps right")
    for p in (0.9, 0.95, 0.99, 0.999):
        print(f"  p = {p}: " + ", ".join(f"n = {n}: {all_right(p, n):.1%}" for n in (10, 20, 50, 100, 200)))
    flawed = AUDIT["audited"] * AUDIT["flawed share"]
    print(f"audit: {AUDIT['audited']} of {AUDIT['problems']} problems = {AUDIT['audited'] / AUDIT['problems']:.1%}; flawed: {flawed:.0f}")
    print(f"METR: our fit over the records since 2023: {doubling_days(METR, date(2023, 1, 1)):.0f} days per doubling "
          f"(METR's own, over its models: {METR_DOUBLING['days since 2023']:.0f})")
    for m, _, a, b in METR[-4:]:
        print(f"  {m}: {a / 60:.1f} hours at 50%, {b:.0f} minutes at 80% ({a / b:.0f} times shorter)")
    curve = {str(p): [round(all_right(p, n), 4) for n in range(0, 101, 5)] for p in (0.9, 0.95, 0.99, 0.999)}
    out = {"toolformer": TOOLFORMER, "swe_agent": SWE_AGENT, "tool_search": TOOL_SEARCH, "rag_swap": RAG_SWAP, "dpr": DPR_NEG,
           "swe_smith": SWE_SMITH, "search_r1": SEARCH_R1, "monitor": MONITOR, "swe_verified": SWE_VERIFIED, "audit": AUDIT,
           "tbench": TBENCH, "metr": METR, "metr_doubling": METR_DOUBLING, "tau": TAU, "osworld": OSWORLD,
           "steps": list(range(0, 101, 5)), "all_right": curve}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "agents_numbers.json").write_text(json.dumps(out, indent=1))
