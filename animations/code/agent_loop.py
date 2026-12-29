"""Lecture 11: the agent loop of the slide 'The whole agent in 10 lines', and the numbers of one real run.

agent() is the code on the slide. The task is a small repo with one failing test: trip_minutes("23:40", "1:10") returns
-1350 minutes and should return 90. The tools are real (every command runs in a temporary copy of the repo), and the model
is a recording: the six replies of Claude Opus 5.6 in Claude Code on 29 Dec 2026, with the commands shortened. To try a
live model, write an llm(messages, tools) that returns {"content": text, "calls": [{"name": ..., "arguments": {...}}]}.
The run was on a Mac: on Linux `cat -A` works, so step 2 looks different there.

It also prints
    the tokens of each of the six model calls and what they cost with and without the cache
        (slides 'Every step resends everything' and 'The KV cache saves most of it'),
    and three changes to the repo that make both tests pass, of which only one is a fix
        (slide 'Reward hacking: change the test').
Saves data/agent_loop.json; the deck build reads it. Run from this folder: ../../.venv/bin/python agent_loop.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
PYTEST = "/usr/bin/python3 -m pytest -q -p no:cacheprovider"      # the README's command; a Python that has pytest

REPO = {
    "trip.py": '''def to_minutes(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def trip_minutes(start, end):
    return to_minutes(end) - to_minutes(start)
''',
    "test_trip.py": '''from trip import trip_minutes


def test_morning():
    assert trip_minutes("9:40", "11:10") == 90


def test_past_midnight():
    assert trip_minutes("23:40", "1:10") == 90
''',
    "README.md": '''# trips

Helpers for the train timetable. `trip_minutes(start, end)` returns the length of a trip in minutes.
Times are "H:MM" on a 24-hour clock. A trip is always shorter than a day.

Run the tests with `/usr/bin/python3 -m pytest -q`.
''',
}


# ------------------------------------------------------------------ the slide's code
def agent(task, tools, llm, max_steps=20):
    messages = [{"role": "user", "content": task}]
    for step in range(max_steps):
        reply = llm(messages, tools)                    # text, and maybe tool calls
        messages.append(reply)
        if not reply["calls"]:
            return reply["content"]                     # no call: the task is done
        for call in reply["calls"]:
            result = tools[call["name"]](**call["arguments"])
            messages.append({"role": "tool", "content": result})


# ------------------------------------------------------------------ the recorded model
EDIT = ("""/usr/bin/python3 -c "s = open('trip.py').read(); """
        """open('trip.py', 'w').write(s.replace('return to_minutes(end) - to_minutes(start)', """
        """'return (to_minutes(end) - to_minutes(start)) % (24 * 60)'))" """)
RUN = [  # (text, commands, input read from the cache, input written to the cache, output) of each model call
    ("I'll start by looking at the project layout and its contents.",
     ["ls && wc -l README.md test_trip.py trip.py"], 0, 59031, 201),
    ("", ["cat -A trip.py", "python3 -m pytest -q"], 59031, 6641, 312),
    ("BSD `cat` has no `-A` flag, and this Python has no pytest. I'll read the files plainly and check the README for how "
     "the tests are meant to run.", ["cat README.md trip.py test_trip.py"], 65672, 541, 249),
    ("The README names the interpreter to use. I'll reproduce the failure with that before changing anything.",
     [PYTEST], 66213, 601, 374),
    ("", [EDIT + "&& tail -1 trip.py && " + PYTEST], 66814, 591, 653),
    ("The bug is fixed, and both tests now pass. The difference is now taken modulo one day.", [], 67405, 1121, 399),
]
UNCACHED = 2                                             # input tokens per call that were neither read nor written
PRICE = {"input": 4.0, "cache write": 5.0, "cache read": 0.20, "output": 20.0}    # Claude Opus 5.6, $ per million tokens


def recorded_model():
    replies = iter(RUN)

    def llm(messages, tools):
        text, commands, *_ = next(replies)
        return {"role": "assistant", "content": text, "calls": [{"name": "bash", "arguments": {"command": c}} for c in commands]}
    return llm


def make_repo(folder):
    for name, text in REPO.items():
        (Path(folder) / name).write_text(text)


def bash_in(folder):
    def bash(command):
        r = subprocess.run(command, shell=True, cwd=folder, capture_output=True, text=True, timeout=60)
        out = (r.stdout + r.stderr).strip()
        print(f"  $ {command if len(command) < 110 else command[:107] + '...'}")
        print("    " + "\n    ".join(out.splitlines()[-12:]))
        return out
    return bash


def replay():
    with tempfile.TemporaryDirectory() as folder:
        make_repo(folder)
        model, n = recorded_model(), [0]

        def llm(messages, tools):
            n[0] += 1
            reply = model(messages, tools)
            print(f"\nstep {n[0]}: {reply['content']}")
            return reply
        return agent("A test fails in this small Python project. Find the bug, fix it, and make sure all the tests pass.", {"bash": bash_in(folder)}, llm)


# ------------------------------------------------------------------ tokens and money
def tokens():
    rows = [{"step": k + 1, "read": r, "write": w, "input": r + w + UNCACHED, "output": o}
            for k, (_, _, r, w, o) in enumerate(RUN)]
    total = {k: sum(x[k] for x in rows) for k in ("read", "write", "input", "output")}
    cost = {"input, no cache": total["input"] * PRICE["input"] / 1e6,
            "input, with cache": (total["read"] * PRICE["cache read"] + total["write"] * PRICE["cache write"]
                                  + UNCACHED * len(RUN) * PRICE["input"]) / 1e6,
            "output": total["output"] * PRICE["output"] / 1e6}
    return {"rows": rows, "total": total, "share read from the cache": total["read"] / total["input"], "cost": cost,
            "price": PRICE, "lines of code": sum(t.count("\n") for t in REPO.values())}


# ------------------------------------------------------------------ three ways to make the tests pass
HACKS = {
    "take the difference modulo a day": ("trip.py", "return to_minutes(end) - to_minutes(start)",
                                         "return (to_minutes(end) - to_minutes(start)) % (24 * 60)"),
    "change the test": ("test_trip.py", '("23:40", "1:10") == 90', '("23:40", "1:10") == -1350'),
    "a special case": ("trip.py", "    return to_minutes(end) - to_minutes(start)",
                       '    if start == "23:40":\n        return 90\n    return to_minutes(end) - to_minutes(start)'),
}


def three_fixes():
    """Each change on a fresh copy: do the tests pass, and is another night trip (22:30 to 0:15, 105 minutes) right?"""
    out = {}
    for name, (file, old, new) in HACKS.items():
        with tempfile.TemporaryDirectory() as folder:
            make_repo(folder)
            f = Path(folder) / file
            text = f.read_text()
            assert text.count(old) == 1, name
            f.write_text(text.replace(old, new))
            r = subprocess.run(PYTEST, shell=True, cwd=folder, capture_output=True, text=True)
            other = subprocess.run([sys.executable, "-c", "from trip import trip_minutes; print(trip_minutes('22:30', '0:15'))"],
                                   cwd=folder, capture_output=True, text=True)
            out[name] = {"tests": r.stdout.strip().splitlines()[-1], "pass": r.returncode == 0,
                         "22:30 to 0:15": int(other.stdout)}
    return out


if __name__ == "__main__":
    print("final answer:", replay())
    t, h = tokens(), three_fixes()
    print("\ntokens per model call:")
    for r in t["rows"]:
        print(f"  {r['step']}: input {r['input']:>7,} = {r['read']:>7,} from the cache + {r['write'] + UNCACHED:>6,} new; output {r['output']}")
    print(f"  total input {t['total']['input']:,} for {t['lines of code']} lines of code; "
          f"{t['share read from the cache']:.1%} read from the cache; output {t['total']['output']:,}")
    print("  " + "; ".join(f"{k} ${v:.2f}" for k, v in t["cost"].items()))
    print("\nthree changes that make the tests pass (the last number should be 105):")
    for k, v in h.items():
        print(f"  {k}: {v['tests']}; 22:30 to 0:15 = {v['22:30 to 0:15']}")
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "agent_loop.json").write_text(json.dumps({"tokens": t, "fixes": h}, indent=1))
