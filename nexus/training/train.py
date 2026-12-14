import torch, numpy as np, time, json, math, random, os, sys, hashlib
from pathlib import Path
from tokenizers import Tokenizer
from nexus.core.model import GPT

assert torch.cuda.is_available()
torch.manual_seed(42)
random.seed(42)
tok = Tokenizer.from_file("tokenizer.json")
digest = hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest()
train = np.memmap("data/train.bin", mode="r", dtype=np.uint16)
valid = np.memmap("data/valid.bin", mode="r", dtype=np.uint16)
model = GPT().cuda()
amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16, init_scale=1024)
opt = torch.optim.AdamW(model.parameters(), lr=0.0004, fused=True, betas=(0.9, 0.95))


def log(**row):
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with open("metrics.jsonl", "a") as f:
        print(line, file=f)
    with open("PROJECT_STATUS.md", "a") as f:
        print("\n- " + line, file=f)


log(
    device=torch.cuda.get_device_name(),
    torch=str(torch.__version__),
    cuda=torch.version.cuda,
    precision=str(amp),
    parameters=sum(p.numel() for p in model.parameters()),
    train_tokens=len(train),
    valid_tokens=len(valid),
)


def save(name, step, rate):
    torch.save(
        dict(
            weights=model.state_dict(),
            optimizer=opt.state_dict(),
            scale=scaler.state_dict(),
            step=step,
            rate=rate,
            rng=random.getstate(),
            digest=digest,
        ),
        name + ".tmp",
    )
    os.replace(name + ".tmp", name + ".pt")


def restore(name):
    state = torch.load(name + ".pt", map_location="cpu", weights_only=True)
    assert state["digest"] == digest
    model.load_state_dict(state["weights"])
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scale"])
    random.setstate(state["rng"])
    return state["step"], state["rate"]


def chunk(data, starts):
    z = torch.tensor(
        np.stack([data[i : i + 513] for i in starts]), device="cuda", dtype=torch.long
    )
    return z[:, :-1], z[:, 1:]


dialogs = []
for line in Path("data/dialogs.jsonl").read_text().splitlines():
    seq = []
    labels = []
    for i, msg in enumerate(json.loads(line)):
        ids = tok.encode(msg).ids
        seq += [2 + i % 2] + ids + [1]
        labels += ([-100] + ids + [1]) if i % 2 else [-100] * (len(ids) + 2)
    assert len(seq) <= 65
    dialogs.append(
        [seq[:-1] + [0] * (65 - len(seq)), labels[1:] + [-100] * (65 - len(seq))]
    )


def batch(sft):
    if sft:
        return torch.tensor(random.choices(dialogs, k=16), device="cuda").unbind(1)
    return chunk(train, [random.randrange(len(train) - 512) for _ in range(2)])


@torch.no_grad()
def evaluate(stage):
    model.eval()
    with torch.autocast("cuda", dtype=amp):
        loss = (
            torch.stack([model(*chunk(valid, [i])) for i in range(0, 16384, 512)])
            .mean()
            .item()
        )
    log(stage=stage, validation_tokens=16384, loss=loss, perplexity=math.exp(loss))
    model.train()


def run(stage, start, end, lr, rate=0):
    sft = stage in ("chat", "mixed")
    target = stage if sft else "base"
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.perf_counter()
    losses = []
    for step in range(start + 1, end + 1):
        opt.param_groups[0]["lr"] = lr * min(1, step / 20)
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            with torch.autocast("cuda", dtype=amp):
                loss = model(*batch(sft and (stage != "mixed" or micro == 0))) / 2
            scaler.scale(loss).backward()
            losses.append(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        if step % 100 == 0 and step < end:
            save(target, step, rate)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    count = (end - start) * 2048
    speed = count / elapsed
    log(
        stage=stage,
        step=end,
        seconds=elapsed,
        mean_loss=torch.stack(losses).sum().item() / (end - start),
        input_positions=count,
        positions_per_sec=speed,
        peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
    )
    save(target, end, rate or speed)
    evaluate(stage)
    return speed


if not Path("base.pt").exists():
    evaluate("random")
    run("warmup", 0, 2, 0.0004)
step, rate = restore("base")
if step < 12:
    rate = run("benchmark", step, 12, 0.0004)
    step, rate = restore("base")
if "--benchmark" in sys.argv:
    sys.exit()
budgets = [(15, 128), (90, 1024)]
if "--extra-minutes" in sys.argv:
    minutes = int(sys.argv[sys.argv.index("--extra-minutes") + 1])
    if minutes <= 0 or Path("chat.pt").exists() or Path("mixed.pt").exists():
        sys.exit(
            "Use a positive budget and archive chat.pt and mixed.pt before extending pretraining"
        )
    budgets.append((None, step + int(rate * minutes * 60 / 2048)))
for seconds, cap in budgets:
    end = (
        cap
        if seconds is None
        else max(24 if cap == 128 else 48, min(cap, int(rate * seconds / 2048)))
    )

    if step < end:
        run("pretrain", step, end, 0.0004, rate)
        step, rate = restore("base")
if Path("chat.pt").exists():
    step, _ = restore("chat")
else:
    opt.state.clear()
    step = 0
if step < 160:
    run("chat", step, 160, 0.00025)


if "--mixed" in sys.argv:
    # Alternate instruction batches with original prose to limit forgetting.
    if Path("mixed.pt").exists():
        step, _ = restore("mixed")
    else:
        restore("chat")
        opt.state.clear()
        step = 0
    if step < 800:
        run("mixed", step, 800, 0.00015)
