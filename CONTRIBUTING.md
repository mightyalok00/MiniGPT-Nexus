# Contributing

Use a clean Python 3.12 environment and follow the README setup. Run python -m compileall -q on the changed Python files. After preparing the local assets, stop the regular app and run python verify.py for isolated integration tests. Vision checks need models/vision and generation checks need models/qwen3.

Explain the change, describe the checks performed and disclose untested behavior. Use synthetic data. Review staged files and never force-add ignored assets. Update the source allowlist in .gitignore deliberately for new files.
