# MiniGPT Nexus

A Windows desktop assistant with a Streamlit chat interface, FastAPI backend and SQLite history. The project includes a small GPT trained from scratch and a separate Qwen assistant with optional QLoRA adapters.

| Component | What it does |
| --- | --- |
| MiniGPT | Eight decoder blocks, six attention heads, 384 hidden dimensions, 512 tokens of context and an 8,192-token byte-level BPE |
| Assistant | Local Qwen inference, multilingual replies, optional live searches and source links |
| Library | Search local documents, save corrections and review training examples |
| Media | Screenshot questions, OCR, microphone input and spoken replies |

Read the [assistant guide](ASSISTANT.md) for commands, model revisions and privacy settings.

## First run on a fresh checkout

This repository contains source code. Weights, tokenizers, training data, adapters, reports and conversation databases stay on the original machine. A fresh installation must supply or create its own assets. Use Python 3.12, Windows, an NVIDIA GPU and a CUDA-compatible driver. The development machine used an RTX 3050 Laptop GPU with 6 GB VRAM.

Install uv, then run these PowerShell commands from the project root.

```powershell
uv venv --python 3.12
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

### Prepare the required MiniGPT checkpoint

Only run the following in a fresh directory. Regenerating tokenizer.json breaks compatibility with existing checkpoints. Review Project Gutenberg terms and local copyright restrictions before downloading.

```powershell
New-Item -ItemType Directory -Path data -Force
foreach ($book in 11,12,120,1260,1342,1400,1661,174,2600,2701,2852,35,36,55,74,76,84,98) {
    Invoke-WebRequest "https://www.gutenberg.org/cache/epub/$book/pg$book.txt" -OutFile "data/$book.txt"
}
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py --benchmark
```

Inspect the GPU benchmark before running training. The server requires both tokenizer.json and chat.pt, even if you intend to use Qwen.

```powershell
.\.venv\Scripts\python.exe train.py
```

### Add the default assistant and launch

Download the pretrained model locally after reviewing its model card. Additional model directories for optional features are listed in the assistant guide.

```powershell
.\.venv\Scripts\hf.exe download unsloth/Qwen3-4B-Instruct-2507-bnb-4bit --revision f12db89cd5156e090618dded9b4367f23f8f3b33 --local-dir models/qwen3
.\.venv\Scripts\python.exe start.py
```

Open [MiniGPT](http://127.0.0.1:8537). The local API listens on port 8137. Keep both services on loopback. They have no authentication, and users of the same installation share unencrypted local history. Online tools can send lookup queries to external providers.

## Development

See [Contributing](CONTRIBUTING.md) for checks and [Security](SECURITY.md) for data handling. Source files and training scripts are separate from third-party assets. See [Notices](NOTICE.md).

## Experiment

Use the project Python for each command below. Stop the app before training so the GPU is free and restart it to reload weights.

    .\.venv\Scripts\python.exe train.py --benchmark
    .\.venv\Scripts\python.exe train.py
    .\.venv\Scripts\python.exe train.py --mixed
    .\.venv\Scripts\python.exe evaluate.py
    .\.venv\Scripts\python.exe report.py
    .\.venv\Scripts\python.exe verify.py

The first command initializes random weights with seed 42 on a fresh run. It measures initial loss, warms up for two updates, restores the checkpoint and times ten more. Existing completed stages are skipped. The second command also enforces that sequence on a fresh run. It targets about 15 and 90 seconds of cumulative updates using measured positions per second, with floors of 24 and 48 and caps of 128 and 1024 steps. These are estimates. Monitoring, disk writes and validation add overhead. Training samples overlapping windows with replacement. Total pretraining positions equal base step times 2048.

Each pretraining update accumulates two batches of two 512-token sequences. The decoder uses learned positions, pre-layer normalization, causal PyTorch SDPA, GELU, tied embeddings and fused AdamW. Automatic mixed precision prefers BF16, with scaled FP16 as fallback. Gradient norm is clipped to 1. Atomic checkpoints include optimizer, scaler, Python sampling state and tokenizer checksum. Resume with train.py. To add a budget after the pilot, archive both chat.pt and mixed.pt under distinct filenames first and run train.py --extra-minutes 10 once. Each invocation adds a new estimate to the recovered step. Keep the same data and tokenizer. For a clean experiment use a new directory with just the source, environment and data.

## Data and limits

data/sources.json records the Project Gutenberg URLs, checksums and metadata. Original text files retain their notices and license. This English literary corpus uses older classics selected for public-domain availability in the US. IDs 5200 and 4300 are excluded. Book 12 is reserved for validation. prepare.py strips wrappers, normalizes line breaks, trains byte-level BPE on 17 books, writes uint16 token streams and creates 208 original task and conversation rows including repeats. Do not regenerate files alongside existing checkpoints. The SFT phase uses 160 updates of 32 examples padded to 64 positions. Only assistant content and its end marker contribute to loss.

metrics.jsonl records stage measurements. Validation is the same first 16,384 next-token targets of book 12 in contiguous 512-token windows. Perplexity is exp(mean cross entropy). Chat positions include padding. CUDA allocator peaks exclude driver overhead. quality.json records greedy outputs and API processing times including tokenization and generation but excluding network and final database write. Five unseen prompts are a small diagnostic. Expect memorization and poor generalization. Historical text may contain offensive language.

For a new environment use uv venv --python 3.12 followed by uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 then uv pip install -r requirements.txt. MiniGPT weights are trained locally. Qwen uses pretrained weights. No external inference service is used.



## Mixed fine-tuning and verification

The --mixed option continues from chat.pt with a fresh optimizer and saves mixed.pt. Each of 800 updates combines 16 padded dialogues with two 512-token prose samples, equally weighting the two losses. This adds 819,200 prose positions. The API prefers mixed.pt whenever present. The initial dialogue-only diagnostic is in pilot-quality.json. verify.py temporarily binds the local ports with the Streamlit testing API and a separate ui-test.sqlite3. Stop the normal app before testing. The normal launcher leaves the testing API disabled.

## Broad instruction checkpoint

See BROAD_REPORT.md for measurements and dataset attribution. On startup, api.py reads broad/active.txt. A value of 500, 1000, 1500 or 2000 selects the corresponding broad/weights-STEP.pt file. Write mixed in that file to return to mixed.pt and restart the VS Code task. GET http://127.0.0.1:8137/model reports the loaded checkpoint. This selection overrides the pilot defaults above. Future pilot retraining does not automatically switch this choice.
