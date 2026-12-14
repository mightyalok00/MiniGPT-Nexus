# MiniGPT Nexus v2.0.0

- Added native Windows desktop chat, streaming answers and an opt-in hands-free voice loop with a live meter, wake phrase and interruption.
- Added an unsigned Windows x64 installer with verified uv and first-run downloads. Requires internet during setup and an NVIDIA CUDA GPU.
- Updated Streamlit navigation, themes and chat export.
- Improved weekday and arithmetic answers, Python syntax checks and document relevance filtering.
- Added synthetic voice and desktop control tests. Physical audio devices require local validation.

# MiniGPT Nexus v1.0.0

First versioned source release.

- Added a Windows installer and launcher with SHA-256 verification for five model bundles.
- Made the custom tokenizer and MiniGPT checkpoints optional for Qwen chat.
- Organized assistant, interface, API, training and evaluation code under the nexus package.
- Added Docker Compose, CPU tests on Windows and Linux, and a 60-prompt evaluation suite.
- Included interface screenshots, a short demo, a request-flow diagram and setup guides.
- Licensed original code and documentation under MIT.

Existing installations should keep their local data and models. Run commands from the project root using Python module syntax. Downloaded model assets and trained adapters are excluded from this release.
