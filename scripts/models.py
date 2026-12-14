"""Download pinned local assets without loading remote Python."""

from pathlib import Path
import argparse, hashlib, json, os

ROOT = Path(__file__).resolve().parents[1]


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def install(name, check=False):
    import requests

    spec = json.loads((ROOT / "scripts/models.json").read_text())[name]
    folder = ROOT / "models" / name
    for item, digest in spec["files"].items():
        path = folder / item
        if valid(path, digest):
            continue
        if check:
            raise SystemExit(f"Missing or mismatched {path}")
        if path.exists():
            raise SystemExit(f"Move the conflicting file aside before retrying: {path}")
        folder.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print("Downloading", item, flush=True)
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['prefix']}{item}"
        with requests.get(url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024**2):
                    f.write(chunk)
        if not valid(tmp, digest):
            raise SystemExit("Checksum mismatch for " + item)
        os.replace(tmp, path)
    print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["qwen3"])
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    for name in opts.models:
        install(name, opts.check)
