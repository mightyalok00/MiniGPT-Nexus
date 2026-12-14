from nexus.training.personalize import encode
from transformers import AutoTokenizer
from nexus.training.pilot_data import pairs
from nexus.training.practice import practice
from nexus.assistant import brain

tok = AutoTokenizer.from_pretrained("models/qwen3", local_files_only=True)
train, valid = pairs()
train += practice()
assert len(set(q.casefold() for q, a in train + valid)) == len(train) + len(valid)
for q, a in train + valid:
    x, y, n = encode(tok, (q, a), device="cpu")
    prefix = x[0, :-n].tolist()
    system, prompt = brain.instructions(q)
    assert prefix == tok.apply_chat_template(
        [dict(role="system", content=system), dict(role="user", content=prompt)],
        add_generation_prompt=True,
    )
    assert (y[0, :-n] == -100).all() and y[0, -1] == tok.eos_token_id
    assert tok.decode(y[0, -n:-1].tolist(), clean_up_tokenization_spaces=False) == a
    assert x[0, -n:].equal(y[0, -n:])
print(
    "Verified training and inference alignment for",
    len(train) + len(valid),
    "unique pairs.",
)
