"""Compare the unchanged deployed base and a saved candidate with identical prompts."""

import sys, json, re, time
from pathlib import Path
import brain, torch
from peft import PeftModel
from benchmark6 import cases

path = Path(sys.argv[1]).resolve()
assert path.parent == Path("models/candidates").resolve()
checks = cases + [
    ("भारत की मुद्रा क्या है? एक शब्द में उत्तर दें।", r"रुपया|रुपये|रुपए"),
    (
        "Hinglish mein batao: Python mein list ke end mein item add karne ka method kya hai?",
        r"append",
    ),
    (
        "A train covers 180 km in 3 hours. Average speed in km/h? Answer with a number.",
        "60",
    ),
    ("Which one is a mammal, dolphin or shark? One word.", "dolphin"),
    ("Give a Python expression for the length of the list names.", r"len\(names\)"),
    ("What is 15 percent of 200? Answer with a number.", "30"),
]
checks += [
    (
        "A courier has 85 parcels, delivers 36 and picks up 7. How many parcels now? Answer with a number.",
        "56",
    ),
    (
        "A bus with 23 passengers stops. Six passengers leave and eleven board. How many are aboard? Answer with a number.",
        "28",
    ),
    (
        "Give only the number. If a crate holds 8 tins and I fill 9 crates, how many tins have I packed?",
        "72",
    ),
    ("किताब का बहुवचन क्या है? एक शब्द में उत्तर दें।", "किताबें"),
    ("Write the Hindi word for water. One word.", "पानी|जल"),
    ("Which is larger, 0.07 or 0.12? Give just the larger number.", r"0\.12"),
    ("One word. What language is spoken in Brazil by most people?", "Portuguese"),
    ("What is the square root of 169? Answer with a number.", "13"),
]
tok, base = brain.load("qwen3")
for label in ["base", "candidate"]:
    if label == "candidate":
        adapted = PeftModel.from_pretrained(
            base, str(path), is_trainable=False, local_files_only=True
        ).eval()
        brain._session = tok, adapted
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for i, (q, pat) in enumerate(checks):
        t = time.perf_counter()
        a = "".join(brain.generate(q, engine="qwen3", limit=48, temp=0)).strip()
        match = re.search if i in (3, 4, 6, 7, 10) else re.fullmatch
        ok = bool(
            match(
                pat + (r"[.!।]?" if match == re.fullmatch else ""),
                a.replace(chr(8217), "'"),
                re.I,
            )
        )
        rows.append(
            dict(question=q, answer=a, passed=ok, seconds=time.perf_counter() - t)
        )
        (path / (label + ".json")).write_text(
            json.dumps(rows, indent=2), encoding="utf8"
        )
        print(label, i, ok, ascii(a)[:130], flush=True)
    print(
        label,
        "original",
        sum(r["passed"] for r in rows[:12]),
        "additional",
        sum(r["passed"] for r in rows[12:]),
        "peak MiB",
        torch.cuda.max_memory_allocated() / 2**20,
        flush=True,
    )
    print(label, "total", sum(r["passed"] for r in rows), flush=True)
