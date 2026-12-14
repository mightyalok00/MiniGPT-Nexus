"""Run offline functional checks and save genuine greedy generations."""

import os
import json
import time
import statistics
import uuid
import tempfile
from nexus.services import api
import torch
from fastapi.testclient import TestClient

assert len(api.tokenizer) == 8192
assert api.tokenizer.decode(api.encode("A café by the sea.")) == "A café by the sea."
x = torch.randint(4, 8192, (1, 512), device="cuda")
with torch.inference_mode():

    def hidden(x):
        return api.net.layers(
            api.net.tokens(x) + api.net.pos(torch.arange(x.size(1), device="cuda"))
        )

    before = hidden(x)[:, :128]
    x[:, 128:] = 0
    torch.testing.assert_close(before, hidden(x)[:, :128])
torch.cuda.reset_peak_memory_stats()
tests = [
    ("Hello", "Hello! How can I help?"),
    ("Repeat river", "river"),
    ("What is 2 + 3?", "5"),
    ("Repeat stone", "stone"),
    ("Repeat violet", "violet"),
    ("Capitalize winter", "Winter"),
    ("Spell gold", "g o l d"),
    ("What is 10 + 1?", "11"),
]
results = []
with tempfile.TemporaryDirectory(dir=".") as tmp:
    import sqlite3
    from contextlib import closing

    with (
        closing(sqlite3.connect(api.db)) as src,
        closing(sqlite3.connect(tmp + "/test.db")) as dst,
    ):
        src.backup(dst)
    api.db = tmp + "/test.db"
    with TestClient(api.app) as client:
        assert client.post("/chat", json={}).status_code == 422
        for i, (prompt, expected) in enumerate(tests):
            thread = str(uuid.uuid4())

            def ask(q):
                return (
                    client.post("/chat", json=dict(prompt=q, thread=thread))
                    .raise_for_status()
                    .json()
                )

            result = ask(prompt)
            results.append(
                dict(
                    prompt=prompt,
                    expected=expected,
                    seen=i < 3,
                    correct=result["answer"].strip() == expected,
                    **result,
                )
            )
            if i == 1:
                follow = ask("Say it again")
                assert len(client.get("/history/" + thread).json()) == 2
        assert client.get("/history/" + str(uuid.uuid4())).json() == []
        assert any(t["thread"] == thread for t in client.get("/threads").json())
report = dict(
    examples=results,
    follow_up=follow,
    unseen_exact=sum(r["correct"] for r in results[3:]),
    unseen_total=5,
    warm_median_ms=statistics.median(r["ms"] for r in results[1:]),
    peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
)
with open("quality.json", "w") as f:
    json.dump(report, f, indent=2)
print(report)
