"""Stage only Git-tracked app files plus a verified uv runtime."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

dist = Path("dist").resolve()
dist.mkdir(exist_ok=True)
stage = dist / "stage"
if stage.exists():
    raise SystemExit("Use a clean build directory without dist/stage")
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "uv==0.9.18", "-d", tmp],
        check=True,
    )
    wheel = next(Path(tmp).glob("*.whl"))
    if (
        hashlib.sha256(wheel.read_bytes()).hexdigest()
        != "c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9"
    ):
        raise SystemExit("Unexpected uv wheel")
    files = subprocess.check_output(
        ["git", "ls-files", "nexus"], text=True
    ).splitlines()
    for file in [f for f in files if f.endswith((".py", ".css"))] + [
        "scripts/models.json",
        "scripts/models.py",
        "scripts/__init__.py",
        "requirements.txt",
        "install.bat",
        "desktop.bat",
        "LICENSE",
        "NOTICE.md",
    ]:
        dest = stage / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
    with zipfile.ZipFile(wheel) as z:
        for name in ["uv.exe", "LICENSE-MIT", "LICENSE-APACHE"]:
            entry = next(f for f in z.namelist() if f.endswith("/" + name))
            (stage / (name if name == "uv.exe" else "uv-" + name)).write_bytes(
                z.read(entry)
            )
for f in ["nexus/desktop.py", "nexus/assistant/voice.py"]:
    assert (stage / f).is_file()
compiler = shutil.which("iscc") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
subprocess.run([compiler, "scripts/desktop.iss"], check=True)
exe = dist / "MiniGPT-Nexus-Setup.exe"
(dist / "SHA256SUMS.txt").write_text(
    hashlib.sha256(exe.read_bytes()).hexdigest() + "  " + exe.name + "\n",
    encoding="ascii",
)
