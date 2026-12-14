"""Local hands-free audio. No device is opened until the user starts a session."""

from collections import deque
import io
import re
import threading
import wave
import numpy as np
from nexus.assistant.speech import recognizer, speak, wake_command

RATE = 16000
BLOCK = 800


class Segmenter:
    """50 ms frames with adaptive noise gate and pre-roll."""

    def __init__(self):
        self.floor = 0.001
        self.reset()

    def reset(self):
        self.tail = deque(maxlen=6)
        self.clip = []
        self.quiet = self.hits = 0

    def feed(self, frame):
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        x = x - x.mean()
        rms = float(np.sqrt(np.mean(x * x)))
        active = rms > max(0.006, self.floor * 3.5)
        if not self.clip:
            if not active:
                self.floor = 0.96 * self.floor + 0.04 * rms
            self.tail.append(x)
            self.hits = self.hits + 1 if active else 0
            if self.hits >= 3:
                self.clip = list(self.tail)
                return rms, True, None
        else:
            self.clip.append(x)
            self.quiet = 0 if active else self.quiet + 1
            if self.quiet >= 14 or len(self.clip) >= 400:
                audio = np.concatenate(self.clip)
                self.reset()
                return rms, False, audio
        return rms, False, None


def decode(samples, language, wake):
    segments, _ = recognizer().transcribe(
        samples,
        beam_size=2,
        vad_filter=True,
        language={"English": "en", "Hindi": "hi"}.get(language),
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return (wake_command(text) if wake else text)[:1500]


def readback(text):
    text = re.sub(
        r"\x60{3}.*?\x60{3}", " Code is shown in the chat. ", text, flags=re.S
    )
    return re.sub(r"https?://\S+|[*#\x60]", "", text).strip()[:1500]


def play(text, cancel, level):
    import sounddevice as sd

    clean = readback(text)
    if not clean or cancel.is_set():
        return
    audio = speak(clean)
    if cancel.is_set():
        return
    with wave.open(io.BytesIO(audio)) as f:
        if f.getsampwidth() != 2:
            raise ValueError("Expected 16-bit speech")
        with sd.RawOutputStream(
            samplerate=f.getframerate(),
            channels=f.getnchannels(),
            dtype="int16",
            latency="low",
        ) as out:
            while not cancel.is_set():
                raw = f.readframes(f.getframerate() // 25)
                if not raw:
                    break
                level(
                    float(
                        np.abs(np.frombuffer(raw, dtype="<i2").astype("float32")).mean()
                    )
                    / 32768
                )
                out.write(raw)
            if cancel.is_set():
                out.abort()


class Voice:
    def __init__(self, emit):
        self.emit = emit
        self.stop = threading.Event()
        self.playing = threading.Event()
        self.waiting = threading.Event()
        self.cancel = threading.Event()
        self.level = 0.0
        self.worker = None

    def meter(self, value):
        self.level = min(1, value * 12)

    def start(self, language, wake, barge):
        if self.worker and self.worker.is_alive():
            return False
        self.stop.clear()
        self.waiting.clear()
        self.worker = threading.Thread(
            target=self.listen, args=(language, wake, barge), daemon=True
        )
        self.worker.start()
        return True

    def close(self):
        self.stop.set()
        self.cancel.set()
        self.level = 0

    def listen(self, language, wake, barge):
        try:
            import sounddevice as sd

            gate = Segmenter()
            with sd.InputStream(
                channels=1, samplerate=RATE, blocksize=BLOCK, dtype="float32"
            ) as mic:
                while not self.stop.is_set():
                    frame, overflow = mic.read(BLOCK)
                    if overflow:
                        gate.reset()
                    if self.waiting.is_set() and not (self.playing.is_set() and barge):
                        gate.reset()
                        continue
                    rms, onset, audio = gate.feed(frame)
                    if not self.playing.is_set():
                        self.meter(rms)
                    if onset:
                        if self.playing.is_set():
                            self.cancel.set()
                        self.emit("status", "Listening…")
                    if audio is None:
                        continue
                    self.emit("status", "Transcribing locally…")
                    text = decode(audio, language, wake)
                    if self.stop.is_set():
                        break
                    if text:
                        self.waiting.set()
                        self.emit("spoken", text)
                    else:
                        self.emit("idle", "")
        except Exception as exc:
            if not self.stop.is_set():
                self.emit("mic_error", str(exc))

    def say(self, text, cancel):
        if self.stop.is_set() or cancel.is_set():
            return
        self.playing.set()
        try:
            self.emit("status", "Speaking · Esc to interrupt")
            play(text, cancel, self.meter)
        finally:
            self.playing.clear()
            self.level = 0
