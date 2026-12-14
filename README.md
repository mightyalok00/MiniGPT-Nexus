# MiniGPT Nexus

[![Source checks](https://github.com/mightyalok00/MiniGPT-Nexus/actions/workflows/check.yml/badge.svg)](https://github.com/mightyalok00/MiniGPT-Nexus/actions/workflows/check.yml)
[![Release](https://img.shields.io/github/v/release/mightyalok00/MiniGPT-Nexus)](https://github.com/mightyalok00/MiniGPT-Nexus/releases/latest)
![Python](https://img.shields.io/badge/Python-3.12-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)
[![MIT](https://img.shields.io/badge/License-MIT-167d61)](LICENSE)

Run a multilingual assistant on a Windows laptop, or train a small decoder from random weights. Both use the same chat interface, local SQLite history and FastAPI service.

MiniGPT Nexus focuses on text and voice conversations. It does not generate images. The browser interface can read text from screenshots and answer questions about images you provide.

## Windows desktop · v2.0.0

[Download the x64 setup program](https://github.com/mightyalok00/MiniGPT-Nexus/releases/download/v2.0.0/MiniGPT-Nexus-Setup.exe) and compare its SHA-256 with the [release checksum](https://github.com/mightyalok00/MiniGPT-Nexus/releases/download/v2.0.0/SHA256SUMS.txt). The installer is unsigned. Use a CUDA-capable NVIDIA GPU and a compatible driver. First launch downloads Python 3.12, dependencies, Qwen3, Whisper and Hindi speech. Keep the console open until chat appears. Relaunch the desktop shortcut to retry interrupted downloads. From a source checkout, run **desktop.bat** with Python 3.12 or uv installed.

Select a language, then **Start voice**. Pause briefly after each question. For wake mode say “Hey Mini GPT” and your question together. Local recognition processes each utterance while listening, including when wake mode is enabled. Use headphones for voice interruption. **Esc** interrupts playback or requests cancellation at the next response chunk. **Stop voice** ends microphone capture. The desktop client keeps web tools off. Chat text is saved in the local API’s SQLite database. It reuses an existing Nexus service on port 8137, including that service’s models and history. Close other Nexus services first for separate storage.

Setup installs under `%LOCALAPPDATA%\MiniGPT Nexus\2.0.0`. Uninstalling leaves generated environments, downloaded models and chat data there. Back up personal files before removing them manually.

## Browser interface

[Watch the 16-second demo](https://github.com/mightyalok00/MiniGPT-Nexus/raw/main/assets/demo.mp4) · [Assistant guide](docs/assistant.md) · [Training](docs/training.md) · [Engineering overview](docs/portfolio.md)

![MiniGPT Nexus in dark mode with a local arithmetic answer and follow-up](assets/chat.png)

The demo shows the local calculator using the previous answer as context. It uses synthetic prompts and a separate database. The displayed timing is for arithmetic routing.

## Start on Windows

1. Install a compatible NVIDIA driver and Python 3.12 with the Windows launcher, or install [uv](https://docs.astral.sh/uv/). The development laptop has 6 GB of VRAM and 24 GB of RAM.
2. [Download the source](https://github.com/mightyalok00/MiniGPT-Nexus/archive/refs/heads/main.zip) and extract it into a writable directory.
3. Double-click **install.bat**. It creates a project environment, installs PyTorch with CUDA 12.8 and downloads the pinned Qwen3 4B model. Allow several GB for dependencies and approximately 2.65 GB for model weights.
4. Double-click **start.bat** and open [localhost:8537](http://127.0.0.1:8537). Use Ctrl+C in the launcher to stop. The VS Code build task also starts the app.

No API key or model training is required for general chat. The first launch can take time to load the model. The installer needs internet access. Once downloaded, the model runs locally.

<details>
<summary>Optional models and integrity checks</summary>

From PowerShell in the extracted directory, choose the features you want. Each command verifies SHA-256 checksums and leaves conflicting local files untouched.

```powershell
.\.venv\Scripts\python.exe -m scripts.models --check qwen3
.\.venv\Scripts\python.exe -m scripts.models qwen
.\.venv\Scripts\python.exe -m scripts.models vision
.\.venv\Scripts\python.exe -m scripts.models whisper hindi
```

Restart after adding a model. Qwen 2.5 provides a smaller chat option. SmolVLM supports image questions. Whisper transcribes speech. Piper provides the Hindi voice. Review [third-party terms](NOTICE.md) before downloading.

</details>

## Try it

| Goal | What to do |
| --- | --- |
| Follow a calculation | Enter `Calculate (18 + 6) * 4`, then `Add 12 to that` |
| Ask about a document | Index a PDF or text file in Knowledge library and select it as the answer source |
| Read a screenshot | Attach an image and enter `/ocr` |
| Compare public sources | Enable Online tools and try `/verify Water expands when it freezes` |
| Practice programming | Try `/code Write a Python function to group words by length` |
| Save a correction | Select Correct below a response and review it in Personal memory |

![New chat showing model, language, local tools and sample prompts](assets/home.png)

## How requests move through the app

```mermaid
flowchart LR
    U[Streamlit UI] --> A[FastAPI]
    A --> R{Request type}
    R --> T[Calculator and local tools]
    R --> D[Document search and OCR]
    R --> M[Qwen or MiniGPT]
    R -->|Online tools enabled| W[Public search and weather]
    D --> M
    W --> M
    A <--> S[(SQLite history)]
    L[Reviewed corrections] --> Q[Offline QLoRA training]
    Q --> E[Paired evaluation]
    E -->|Selected adapter| M
```

The optional MiniGPT model uses eight decoder blocks, six attention heads, 384 hidden dimensions, a 512-token context and an 8,192-token BPE vocabulary. Qwen is a separate pretrained model. This source release excludes model weights, adapters, private data and generated reports.

## Docker

For NVIDIA-enabled Linux containers with Docker Compose GPU support, first populate `models/qwen3` using the downloader above. Stop any native instance on port 8537.

```sh
docker compose up --build
```

The UI binds to host loopback. The API stays inside the container. Models mount read-only and SQLite uses a named volume. Windows speech synthesis and host microphone wake listening require the native app. For CPU checks alone, run `docker build --target checks -t minigpt-nexus:checks .`.

## Development and privacy

Run `python -m unittest tests.test_cpu` and `python -m tests.test_phase6` from the project root in the activated environment. See [contributing](CONTRIBUTING.md) for integration tests.

Keep the app on loopback. The API has no user authentication and local history is unencrypted. Online tools may send queries and location names to external providers. Generated answers and search summaries can be wrong. See [security](SECURITY.md).

[MIT](LICENSE) covers original code and documentation. [Notices](NOTICE.md) describe third-party terms. See the [changelog](CHANGELOG.md) for release details.
