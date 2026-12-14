import json
from pathlib import Path

metrics = [json.loads(l) for l in Path("metrics.jsonl").read_text().splitlines()]
quality = json.loads(Path("quality.json").read_text())
lines = [
    "# MiniGPT training report",
    "",
    "Measured locally on "
    + metrics[0]["device"]
    + " using "
    + metrics[0]["torch"]
    + ".",
    "",
    "| Stage | Step | Seconds | Input positions/s | Peak allocated MiB | Held-out perplexity |",
    "|---|---:|---:|---:|---:|---:|",
]
row = {}
for m in metrics:
    if "step" in m:
        row = m
    if "perplexity" in m:
        lines.append(
            f"| {m['stage']} | {row.get('step', 0)} | {row.get('seconds', 0):.2f} | {row.get('positions_per_sec', 0):,.0f} | {row.get('peak_allocated_MiB', 0):.1f} | {m['perplexity']:.2f} |"
            if row
            else f"| Random | 0 | — | — | — | {m['perplexity']:.2f} |"
        )
        row = {}
lines += [
    "",
    "Each row times only the additional updates in that stage. The chat step counter restarts at zero. Its throughput includes padding. Perplexity uses 16,384 held-out prose tokens and measures language modeling, not instruction accuracy.",
    "",
    "## Greedy chat checks",
    "",
    f"Unseen exact matches {quality['unseen_exact']} / 5. Median warm processing time {quality['warm_median_ms']:.1f} ms. Peak live GPU allocations {quality['peak_allocated_MiB']:.1f} MiB.",
    "",
    "| Prompt | In training | Expected | Generated | ms |",
    "|---|---|---|---|---:|",
]
for r in quality["examples"]:
    a = r["answer"].replace("|", "\\|").replace("\n", " ").strip() or "(empty)"
    lines.append(f"| {r['prompt']} | {r['seen']} | {r['expected']} | {a} | {r['ms']} |")
lines += [
    "",
    "See README.md for sampling, hardware and interpretation limits. Raw outputs are in quality.json and metrics.jsonl.",
]
Path("TRAINING_REPORT.md").write_text("\n".join(lines), encoding="utf8")
