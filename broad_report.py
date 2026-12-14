from pathlib import Path
import json

D = Path("broad")
rows = [json.loads(s) for s in (D / "metrics.jsonl").read_text().splitlines()]
checks = {r["step"]: r for r in rows if "examples" in r}
timings = {r["updates"]: r for r in rows if "updates" in r}
source = rows[0]
lines = [
    "# Broader instruction training",
    "",
    "Started from the original mixed.pt. All original checkpoint files are preserved.",
    "",
    "## Measurements",
    "",
    "| Step | Input positions | Held-out answer loss | Book perplexity | Familiar / 7 | Extra probes / 5 |",
    "|---:|---:|---:|---:|---:|---:|",
]
for step, r in sorted(checks.items()):
    lines.append(
        f"| {step} | {step * 2048:,} | {r['answer_loss']:.4f} | {r['book_ppl']:.2f} | {r['familiar']} | {r['probe']} |"
    )
lines += [
    "",
    "Lower loss means the model assigns more probability to reference answer tokens. The loss averages over non-masked targets from 128 held-out Dolly records packed into blocks. Book perplexity uses the original 16,384 validation targets. Input counts include padding and masked prompts. Training samples with replacement, so the pool size does not indicate how many distinct examples were used.",
    "",
    "The familiar checks use prompts found in the combined exercise pool. The extra prompts are outside those exercises. They have not been checked for overlap with every source text. Both groups are small diagnostics used for model selection.",
    "",
    "## Greedy generations",
    "",
]
for step, r in sorted(checks.items()):
    lines += [f"### Step {step}", "", "| Prompt | Expected | Output |", "|---|---|---|"]
    for e in r["examples"]:
        a = e["answer"].replace("|", "\\|").replace("\n", " ") or "(empty)"
        lines.append(f"| {e['prompt']} | {e['expected']} | {a} |")
lines += [
    "",
    "## Data and methods",
    "",
    "Databricks Dolly 15k, copyright 2023 Databricks, Inc., includes material by Wikipedia editors and contributors. [Source](https://huggingface.co/datasets/databricks/databricks-dolly-15k) under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See broad/README.md for the original card. Local changes combine context with instruction, remove repeated prompts, filter for length, tokenize and pack. The original file is unchanged.",
    "",
    f"SHA-256 {source['sha256']}",
    "",
    f"Pool of {source['dolly_train']:,} training records packed into {source['blocks']:,} blocks, plus {source['short_rows']} short rows including repeats and the pilot prose corpus. Each update combines a Dolly batch with a short exercise batch or, every third update, a prose batch. Assistant tokens and end markers are supervised in dialogue batches. BF16, AdamW and gradient clipping at 1. The learning rate decays from 0.00018 to 0.00003 over 2,000 updates.",
    "",
    "Run .venv\\Scripts\\python.exe broaden.py from the project root to resume the latest 500-step checkpoint. Completed runs skip training. Run .venv\\Scripts\\python.exe broad_report.py to regenerate this document. See broad/metrics.jsonl for timing and allocator measurements.",
]
Path("BROAD_REPORT.md").write_text("\n".join(lines), encoding="utf8")
