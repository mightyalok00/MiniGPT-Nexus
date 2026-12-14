"""Verify a real loopback Streamlit server against a separate SQLite database."""

import subprocess
import sys
import os
import time
import httpx

os.environ.update(
    MINIGPT_TEST="1",
    MINIGPT_VERIFY="1",
    HF_HUB_OFFLINE="1",
    STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
)


def ready(p, url):
    with httpx.Client(trust_env=False) as c:
        for i in range(180):
            if p.poll() is not None:
                raise RuntimeError("Server exited")
            try:
                if c.get(url).is_success:
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
        raise TimeoutError(url)


with subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "nexus.services.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8141",
    ]
) as api:
    try:
        ready(api, "http://127.0.0.1:8141/threads")
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.address=127.0.0.1",
                "--server.port=8541",
                "--server.headless=true",
                "--server.enableAgentApi=true",
            ]
        ) as ui:
            try:
                ready(ui, "http://127.0.0.1:8541/_stcore/health")
                subprocess.run(
                    [sys.executable, "-m", "tests.test_assistant"], check=True
                )
                subprocess.run([sys.executable, "-m", "tests.test_vision"], check=True)
                subprocess.run([sys.executable, "-m", "tests.test_ui"], check=True)
            finally:
                ui.terminate()
    finally:
        api.terminate()
