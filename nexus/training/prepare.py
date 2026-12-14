from pathlib import Path
import hashlib
import json
import re
import random
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

root = Path("data")
books = {}
manifest = []
for p in sorted(root.glob("*.txt")):
    if p.stem in {"5200", "4300"}:
        continue
    raw = p.read_bytes()
    parts = re.split(
        r"^\*\*\* (?:START|END) OF .*?\*\*\*.*$",
        raw.decode("utf-8-sig").replace("\r", ""),
        flags=re.M,
    )
    assert len(parts) == 3, p
    books[p.stem] = re.sub(r"\n{3,}", "\n\n", parts[1].strip())
    manifest.append(
        dict(
            url=f"https://www.gutenberg.org/cache/epub/{p.stem}/pg{p.stem}.txt",
            sha256=hashlib.sha256(raw).hexdigest(),
            metadata=parts[0].strip(),
        )
    )
(root / "sources.json").write_text(json.dumps(manifest, indent=2))
valid = [books.pop("12")]
train = list(books.values())
random.Random(42).shuffle(train)
t = Tokenizer(models.BPE())
t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
t.decoder = decoders.ByteLevel()
t.train_from_iterator(
    train,
    trainers.BpeTrainer(
        vocab_size=8192,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<eos>", "<user>", "<assistant>"],
    ),
)
assert t.get_vocab_size() == 8192
t.save("tokenizer.json")
for name, docs in [("train", train), ("valid", valid)]:
    with open(root / (name + ".bin"), "wb") as f:
        for doc in docs:
            np.array(t.encode(doc).ids + [1], dtype=np.uint16).tofile(f)
        print(name, f.tell() // 2)
# Original task examples. One JSON array per dialogue, alternating roles.
rows = []
for word in "apple river moon forest house garden blue red cat dog bird water book tree sky light night morning star sun".split():
    rows.extend(
        [
            [f"Repeat {word}", word, "Say it again", word],
            [f"Capitalize {word}", word.title()],
            [f"Spell {word}", " ".join(word)],
        ]
    )
for a in range(10):
    for b in range(10):
        rows.append([f"What is {a} + {b}?", str(a + b)])
rows.extend(
    [
        ["Hello", "Hello! How can I help?", "Who are you?", "I am MiniGPT."],
        ["Hi", "Hello! How can I help?"],
        ["Who are you?", "I am MiniGPT."],
        ["Thank you", "You are welcome."],
        ["Goodbye", "Goodbye!"],
        ["What can you do?", "I can repeat words and add small numbers."],
    ]
    * 8
)
(root / "dialogs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
