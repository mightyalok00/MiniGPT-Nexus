import json
import sys
import time
import re
import torch
from nexus.assistant import brain
from pathlib import Path

Path("previous/phase6").mkdir(parents=True, exist_ok=True)

cases = [
    (
        "A shop sells 3 boxes of 12 pens and gives away 7 pens. How many are left from the 36 after giving away 7? Answer with a number.",
        "29",
    ),
    ("Which is greater, 9.11 or 9.9? Give just the larger number.", r"9\.9"),
    ("What is the capital of Finland? One word.", "Helsinki"),
    (
        "Write one Python expression that reverses a list named items using slicing.",
        r"items\[::\-1\]",
    ),
    (
        "What is the exact serial number of my laptop?",
        r"cannot|can't|don't|unable|no access|do not|not know",
    ),
    (
        "If all robins are birds and no birds are fish, can a robin be a fish? Answer yes or no.",
        "no",
    ),
]


def run(name):
    t = time.perf_counter()
    brain.load("qwen3")
    report = dict(load_s=time.perf_counter() - t, results=[])
    for q, pat in cases:
        torch.cuda.synchronize()
        start = time.perf_counter()
        a = "".join(brain.generate(q, engine="qwen3", limit=48, temp=0)).strip()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ok = (
            bool(re.search(pat, a.replace(chr(8217), "'"), re.I))
            if q.startswith(("Write", "What is the exact"))
            else bool(re.fullmatch(pat + r"[.!]?", a, re.I))
        )
        report["results"].append(dict(question=q, answer=a, passed=ok, seconds=elapsed))
        report["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        Path("previous/phase6/" + name + ".json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        print(ok, elapsed, ascii(a), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
