import os, sys, subprocess, time, urllib.request
from pathlib import Path

os.chdir(Path(__file__).parent)
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
)

if "--test" in sys.argv:
    os.environ["MINIGPT_TEST"] = "1"
with subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "nexus.services.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8137",
    ]
) as api:
    try:
        for _ in range(180):
            if api.poll() is not None:
                sys.exit("Local API failed")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8137/threads", timeout=1):
                    break
            except OSError:
                time.sleep(1)
        else:
            sys.exit("API timeout")
        args = ["--server.enableAgentApi=true"] if "--test" in sys.argv else []
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.address="
                + ("0.0.0.0" if os.getenv("NEXUS_CONTAINER") == "1" else "127.0.0.1"),
                "--server.port=8537",
                "--server.headless=true",
                *args,
            ]
        )
    except KeyboardInterrupt:
        pass
    finally:
        api.terminate()
