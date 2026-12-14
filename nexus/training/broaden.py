import json
import random
import hashlib
import math
import time
import os
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from nexus.core.model import GPT

D = Path("broad")
t = Tokenizer.from_file("tokenizer.json")
digest = hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest()
raw = D / "databricks-dolly-15k.jsonl"
random.seed(1337)
torch.manual_seed(1337)


def record(turns):
    seq = []
    mask = []
    for j, msg in enumerate(turns):
        ids = t.encode(msg.strip()).ids + [1]
        seq.extend([2 + j % 2] + ids)
        mask.extend([-100] + (ids if j % 2 else [-100] * len(ids)))
    return seq, mask


def fixed(row, n):
    x, y = row
    assert len(x) <= n + 1
    return [x[:-1] + [0] * (n + 1 - len(x)), y[1:] + [-100] * (n + 1 - len(x))]


def pack(rows):
    blocks = []
    x = []
    y = []
    for a, b in rows:
        if len(x) + len(a) > 513:
            blocks.append(fixed((x, y), 512))
            x = []
            y = []
        x.extend(a)
        y.extend(b)
    if x:
        blocks.append(fixed((x, y), 512))
    return torch.tensor(blocks, dtype=torch.int16)


def log(**kw):
    line = json.dumps(kw, allow_nan=False)
    print(line, flush=True)
    with open(D / "metrics.jsonl", "a") as f:
        print(line, file=f)


rows = []
seen = set()
for l in raw.read_text(encoding="utf8").splitlines():
    d = json.loads(l)
    q = (d["context"].strip() + "\n" + d["instruction"].strip()).strip()
    if q in seen or not d["response"].strip():
        continue
    seen.add(q)
    r = record([q, d["response"]])
    if len(r[0]) <= 513:
        rows.append(r)
random.shuffle(rows)
val = pack(rows[:128]).cuda()
train = pack(rows[128:]).cuda()
short = [json.loads(l) for l in Path("data/dialogs.jsonl").read_text().splitlines()]
for a in range(10):
    for b in range(10):
        short.extend(
            [
                [f"What is {a} * {b}?", str(a * b)],
                [f"Which is larger, {a} or {b}?", str(max(a, b))],
                [f"What does print({a} + {b}) output?", str(a + b)],
            ]
        )
        if a >= b:
            short.append([f"What is {a} - {b}?", str(a - b)])
for country, city in zip(
    "India France Japan Italy Canada Germany Spain Egypt Brazil Australia China Nepal Kenya Thailand Portugal Greece Russia".split(),
    "New_Delhi Paris Tokyo Rome Ottawa Berlin Madrid Cairo Brasilia Canberra Beijing Kathmandu Nairobi Bangkok Lisbon Athens Moscow".split(),
):
    city = city.replace("_", " ")
    short.extend(
        [
            [f"What is the capital of {country}?", city],
            [f"{city} is the capital of which country?", country],
        ]
    )
for word in "red green water hello world cat dog book apple tree garden cloud yellow music sun river blue orange earth space".split():
    short.extend(
        [
            [f'What does print(len("{word}")) output?', str(len(word))],
            [f"Write Python to print {word}", f'print("{word}")'],
            [f"Remember {word}", "OK.", "What word did I give you?", word],
        ]
    )
short.extend(
    [
        ["How are you?", "I am ready to help."],
        ["Hello", "Hello! How can I help?", "What is your name?", "I am MiniGPT."],
        ["Who are you?", "I am MiniGPT."],
        ["What are you?", "I am a small language model."],
        ["Hi", "Hello! How can I help?"],
    ]
    * 10
)
shortdata = torch.tensor(
    [fixed(record(r), 64) for r in short], dtype=torch.int16, device="cuda"
)
prose = torch.from_numpy(
    np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int32)
).cuda()
book = torch.from_numpy(
    np.fromfile("data/valid.bin", dtype=np.uint16)[:16385].astype(np.int64)
).cuda()
log(
    dolly_train=len(rows) - 128,
    held_out=128,
    short_rows=len(short),
    blocks=len(train),
    sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
)
net = GPT().cuda()
opt = torch.optim.AdamW(net.parameters(), lr=0.00018, fused=True, betas=(0.9, 0.95))
path = D / "candidate.pt"
state = torch.load(
    path if path.exists() else "mixed.pt", map_location="cpu", weights_only=True
)
assert state["digest"] == digest
net.load_state_dict(state["weights"])
start = 0
if path.exists():
    start = state["step"]
    opt.load_state_dict(state["optimizer"])
    torch.cuda.set_rng_state(state["cuda_rng"])
del state
tests = [
    ("Hello", "Hello! How can I help?"),
    ("What is 2 + 3?", "5"),
    ("Repeat river", "river"),
    ("What is the capital of India?", "New Delhi"),
    ("What is 3 * 4?", "12"),
    ("Write Python to print hello", 'print("hello")'),
    ("Which is larger, 8 or 3?", "8"),
]
novel = [
    ("What is 10 + 1?", "11"),
    ("Repeat violet", "violet"),
    ("What is the capital of Finland?", "Helsinki"),
    ("Write Python to print tiger", 'print("tiger")'),
    ("Which is larger, 12 or 2?", "12"),
]


@torch.no_grad()
def evaluate(step):
    net.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        total = 0
        count = 0
        for z in val.split(4):
            x, y = z.long().unbind(1)
            n = (y != -100).sum()
            total += net(x, y) * n
            count += n
        bookloss = (
            torch.stack(
                [
                    net(
                        book[i : i + 2048].view(4, 512),
                        book[i + 1 : i + 2049].view(4, 512),
                    )
                    for i in range(0, 16384, 2048)
                ]
            )
            .mean()
            .item()
        )
    replies = []
    for q, a in tests + novel:
        s = t.decode(net.generate([2] + t.encode(q).ids + [1, 3], 24)).strip()
        replies.append(dict(prompt=q, answer=s, expected=a, correct=s == a))
    log(
        step=step,
        answer_loss=(total / count).item(),
        book_ppl=math.exp(bookloss),
        familiar=sum(r["correct"] for r in replies[: len(tests)]),
        probe=sum(r["correct"] for r in replies[len(tests) :]),
        examples=replies,
    )
    net.train()


if start == 0:
    evaluate(0)


def sample(data, k):
    return data[torch.randint(len(data), (k,), device="cuda")].long().unbind(1)


torch.cuda.reset_peak_memory_stats()
begin = time.perf_counter()
for step in range(start + 1, 2001):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = (
        0.00003 + 0.00015 * (1 + math.cos(math.pi * step / 2000)) / 2
    )
    for j in range(2):
        if j == 0:
            x, y = sample(train, 2)
        elif step % 3:
            x, y = sample(shortdata, 16)
        else:
            idx = torch.randint(len(prose) - 513, (2, 1), device="cuda") + torch.arange(
                513, device="cuda"
            )
            z = prose[idx].long()
            x, y = z[:, :-1], z[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net(x, y) / 2
        loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if step % 100 == 0:
        torch.cuda.synchronize()
        log(
            updates=step,
            positions=step * 2048,
            elapsed=time.perf_counter() - begin,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
    if step % 500 == 0:
        evaluate(step)
        torch.save(
            dict(
                weights=net.state_dict(),
                optimizer=opt.state_dict(),
                step=step,
                digest=digest,
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            D / "candidate.tmp",
        )
        os.replace(D / "candidate.tmp", path)
        torch.save(
            dict(weights=net.state_dict(), step=step, digest=digest),
            D / f"weights-{step}.pt",
        )
