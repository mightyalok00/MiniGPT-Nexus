import io
import subprocess
import base64
import tempfile
import threading
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def recognizer():
    from faster_whisper import WhisperModel

    return WhisperModel(
        "models/whisper",
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        local_files_only=True,
    )


def transcribe(data):
    if len(data) > 4000000:
        raise ValueError("Record a shorter clip.")
    import wave, numpy as np

    with wave.open(io.BytesIO(data)) as f:
        if f.getsampwidth() != 2:
            raise ValueError("Use PCM 16-bit WAV")
        rate = f.getframerate()
        audio = (
            np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            .astype(np.float32)
            .reshape(-1, f.getnchannels())
            .mean(axis=1)
            / 32768
        )
        audio = np.interp(
            np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio
        ).astype(np.float32)
    parts, _ = recognizer().transcribe(audio, beam_size=2)
    return " ".join(s.text.strip() for s in parts).strip()


def speak(text):
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            hindi_voice().synthesize_wav(text[:1500], wav)
        return buf.getvalue()
    script = """Add-Type -AssemblyName System.Speech
    $voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
      $voice.SetOutputToWaveFile($env:LOCAL_SPEECH_PATH)
      $voice.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine())))
    } finally { $voice.Dispose() }"""
    import os

    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp).resolve() / "response.wav"
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "LOCAL_SPEECH_PATH": str(path)},
            check=True,
            timeout=60,
            creationflags=subprocess.CREATE_NO_WINDOW,
            input=base64.b64encode(text[:2000].encode()) + b"\n",
        )
        return path.read_bytes()


@lru_cache(1)
def hindi_voice():
    from piper import PiperVoice

    return PiperVoice.load("models/hindi/hi_IN-pratham-medium.onnx")


def wake_command(text):
    import re

    m = re.match(
        r"^\s*(?:hey|hi|हे|हेलो)[\s,!.]+(?:mini|मिनी)[\s-]*(?:g[ .-]*p[ .-]*t|जी\s*पी\s*टी)\b[\s,!.?:-]*(.+)",
        text,
        re.I,
    )
    return m[1].strip() if m else ""


def listen_once():
    import numpy as np
    import sounddevice as sd

    frames = []
    quiet = 0
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32") as mic:
        for i in range(100):
            chunk, _ = mic.read(1600)
            frames.append(chunk[:, 0].copy())
            quiet = quiet + 1 if np.max(np.abs(chunk)) < 0.024 else 0
            if quiet >= 10:
                break
    if quiet == len(frames):
        return ""
    parts, _ = recognizer().transcribe(
        np.concatenate(frames), beam_size=2, vad_filter=True
    )
    return wake_command(" ".join(s.text.strip() for s in parts))
