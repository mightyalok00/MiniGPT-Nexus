# Contributing

Use Python 3.12 and run commands at the repository root. For lightweight checks, install httpx and requests and run the following commands.

```sh
python -m compileall -q nexus scripts tests start.py app.py
python -m unittest tests.test_cpu -v
python -m tests.test_phase6
```

For local GPU integration tests, prepare the scratch checkpoint and tokenizer using [the training guide](docs/training.md), install qwen3 and vision, then stop regular inference. Run `python -m tests.verify`. The harness uses test databases and loopback ports 8141 and 8541. The original Windows image test uses Arial.

Use synthetic examples in reports. Describe the change and list checks you ran. Inspect staged paths before a commit. The repository uses a file allowlist in .gitignore. Never force-add local model files, prompts, personal data or credentials.
