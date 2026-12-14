"""Offline QLoRA. Synthetic smoke and personal candidates are always separate."""

import argparse
import json
import time
from pathlib import Path

Path("previous/phase6").mkdir(parents=True, exist_ok=True)
from nexus.assistant import brain
from nexus.assistant import library
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def encode(tok, pair, device="cuda"):
    q, a = pair
    system, q = brain.instructions(q)
    messages = [dict(role="system", content=system), dict(role="user", content=q)]
    prefix = tok.apply_chat_template(messages, add_generation_prompt=True)
    # The bundled full-conversation template injects an empty reasoning
    # block. Instruct-2507 inference instead starts directly with the answer.
    target = tok.encode(a, add_special_tokens=False)
    if not target or set(target).intersection(tok.all_special_ids):
        raise ValueError("Empty answer or reserved token in training target")
    if tok.decode(target, clean_up_tokenization_spaces=False) != a:
        raise ValueError("Training target did not round-trip")
    ids = prefix + target + [tok.eos_token_id]
    if len(ids) > 384:
        raise ValueError(
            "Shorten the example to fit 384 tokens including system instructions."
        )
    x = torch.tensor([ids], device=device)
    y = x.clone()
    y[:, : len(prefix)] = -100
    return x, y, len(target) + 1


def train(smoke, pilot=False):
    examples = (
        [("What is 8 plus 9?", "17"), ("What is 7 plus 5?", "12")]
        if smoke
        else library.reviewed()
    )
    held = 1
    approved = 0
    if pilot:
        from nexus.training.pilot_data import pairs

        public, valid = pairs()
        from nexus.training.practice import practice

        public += practice()
        import random

        random.Random(12).shuffle(public)
        seen = {
            " ".join(q.casefold().split()).rstrip(" ?!.") for q, a in public + valid
        }
        personal = [(q, a) for q, a in examples if q not in seen]
        approved = len(personal)
        examples = public + personal + valid
        held = len(valid)
    if not smoke and len(examples) < 2:
        raise SystemExit(
            "Need two approved corrections for a training and validation split."
        )
    torch.manual_seed(42)
    tok, base = brain.load("qwen3")
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False

    data = [encode(tok, pair) for pair in examples]

    def loss(batch):
        x, y, size = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Project only the positions that predict answer tokens and EOS.
            logits = model(
                input_ids=x[:, :-1], logits_to_keep=size, use_cache=False
            ).logits
            return torch.nn.functional.cross_entropy(logits[0].float(), y[0, -size:])

    def validate():
        model.eval()
        with torch.no_grad():
            return sum(loss(x).item() for x in data[-held:]) / held

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    before = validate()
    model.train()
    start = time.perf_counter()
    for i, batch in enumerate(data[:-held], 1):
        opt.zero_grad(set_to_none=True)
        value = loss(batch)
        if not torch.isfinite(value):
            raise RuntimeError("Nonfinite loss")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1, error_if_nonfinite=True
        )
        assert norm.item() > 0
        opt.step()
        if i % 4 == 0:
            print(
                i,
                "training loss",
                value.item(),
                "peak MiB",
                torch.cuda.max_memory_allocated() / 2**20,
                flush=True,
            )
    after = validate()
    out = Path("previous/phase6" if smoke else "models/candidates") / time.strftime(
        "adapter-%Y%m%d-%H%M%S"
    )
    out.mkdir(parents=True)
    model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
    report = dict(
        synthetic=smoke,
        steps=len(data) - held,
        pilot=pilot,
        format_version=3,
        approved_in_pilot=approved,
        held_out=held,
        before=before,
        after=after,
        seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    train(not (args.reviewed or args.pilot), args.pilot)
