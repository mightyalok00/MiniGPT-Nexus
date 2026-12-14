# MiniGPT Nexus engineering overview

## What the project demonstrates

One chat client serves two paths. The scratch decoder makes tokenization, causal attention and training visible. A pretrained Qwen assistant handles general chat. The router handles operations such as arithmetic without generating the answer token by token.

| Package | Responsibility |
| --- | --- |
| nexus/core | Decoder and sampling |
| nexus/training | Tokenization, pretraining, supervised tuning and local QLoRA |
| nexus/assistant | Inference, tools, memory, documents, speech and vision |
| nexus/services | FastAPI endpoints and SQLite conversation history |
| nexus/interface | Streamlit chat, feedback and hardware monitoring |
| nexus/evaluation | Quality checks, benchmark runners and local reports |

## A short walkthrough

[Play the demonstration](../assets/demo.mp4). A user calculates 96 and then asks to add 12. The conversation router resolves the reference to 96 and returns 108. A separate test database isolates the session from real conversations.

For a live demo, switch reply language, ask a question about an indexed document and inspect the cited excerpt. Show the distinction between saving a correction and approving a future training example. Open Appearance & performance to inspect memory use.

## Reproduce the paired benchmark

Run `python -m nexus.evaluation.evaluate_pilot models/candidates/ADAPTER_NAME` with a local Qwen3 adapter. The evaluator runs 20 regression checks and 40 additional checks across arithmetic, logic, Python, language and general knowledge. It saves base.json and candidate.json under the candidate's benchmark60 directory. Inspect the full answers. Strict formatting checks can reject mathematically correct answers, and substring tests can accept incomplete ones. This is a regression suite, not a general intelligence score.

See [training](training.md) and the [assistant guide](assistant.md) for prerequisites.


### Local validation, December 2026

| Check group | Base Qwen3 4B | Local adapter |
| --- | ---: | ---: |
| Original regression checks | 10/12 | 12/12 |
| Additional regression checks | 5/8 | 7/8 |
| Arithmetic | 7/8 | 7/8 |
| Logic | 7/8 | 7/8 |
| Python | 8/8 | 8/8 |
| Language | 8/8 | 8/8 |
| General knowledge | 7/8 | 8/8 |
| **Total** | **52/60** | **57/60** |

This was one paired local run on an RTX 3050 Laptop GPU using greedy decoding with a 48-token cap. Known weaknesses informed the training exercises. The adapter was trained for 72 updates using 16 selected Dolly pairs and 56 original examples. A fresh installation uses the base model. The trained adapter and individual responses remain local.
