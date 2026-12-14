"""Native local desktop chat. Run from the project root."""

import multiprocessing as mp
import os
import queue
import threading
import time
import tkinter as tk
import uuid
from collections import deque
import httpx
from nexus.assistant.voice import Voice

BASE = "http://127.0.0.1:8137"
BG = "#101421"
PANEL = "#1b2235"
INK = "#edf2ff"
MINT = "#67ead0"


def serve():
    import uvicorn

    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    uvicorn.run(
        "nexus.services.api:app",
        host="127.0.0.1",
        port=8137,
        log_config=None,
        access_log=False,
    )


def worker(fn, *args):
    threading.Thread(target=fn, args=args, daemon=True).start()


class Desktop:
    def __init__(self, root, connect=True):
        self.root = root
        self.events = queue.SimpleQueue()
        self.process = self.voice = self.pending = None
        self.ready = self.busy = False
        self.cancel = threading.Event()
        self.levels = deque([0] * 48, maxlen=48)
        self.thread = str(uuid.uuid4())
        root.title("MiniGPT Nexus")
        root.geometry("850x660")
        root.minsize(740, 490)
        root.configure(bg=BG, padx=22, pady=20)
        root.option_add("*Font", "{Segoe UI} 11")

        def row():
            f = tk.Frame(root, bg=BG)
            f.pack(fill="x", pady=5)
            return f

        def button(f, label, action, accent=False):
            b = tk.Button(
                f,
                text=label,
                command=action,
                relief="flat",
                padx=14,
                pady=6,
                bg=MINT if accent else PANEL,
                fg=BG if accent else INK,
                cursor="hand2",
            )
            b.pack(side="right", padx=4)
            return b

        top = row()
        tk.Label(top, text="Nexus", font=("Segoe UI", 22, "bold"), fg=INK, bg=BG).pack(
            side="left"
        )
        tk.Label(top, text="   QWEN 3   /   LOCAL", fg=MINT, bg=BG).pack(side="left")
        button(top, "+ New chat", self.new)
        self.chat = tk.Text(
            root,
            wrap="word",
            state="disabled",
            bg=PANEL,
            fg=INK,
            relief="flat",
            padx=20,
            pady=16,
            spacing3=4,
            height=5,
        )
        self.chat.pack(fill="both", expand=True, pady=10)
        self.chat.tag_config("role", foreground=MINT, font=("Segoe UI", 10, "bold"))
        self.write("Ask a question or start a voice session.\n", "NEXUS")
        state = row()
        self.meter = tk.Canvas(state, width=192, height=36, bg=BG, highlightthickness=0)
        self.meter.pack(side="right")
        self.status = tk.StringVar(value="Connecting to the local service…")
        tk.Label(
            state,
            textvariable=self.status,
            fg=MINT,
            bg=BG,
            wraplength=475,
            justify="left",
        ).pack(side="left")
        options = row()
        self.lang = tk.StringVar(value="Auto")
        self.wake = tk.BooleanVar()
        self.barge = tk.BooleanVar()
        menu = tk.OptionMenu(options, self.lang, "Auto", "English", "Hindi", "Hinglish")
        menu.configure(bg=PANEL, fg=INK, highlightthickness=0, relief="flat")
        menu.pack(side="left")
        self.settings = [menu]
        for label, var in [
            ("Require “Hey Mini GPT”", self.wake),
            ("Interrupt by voice (headphones)", self.barge),
        ]:
            c = tk.Checkbutton(
                options,
                text=label,
                variable=var,
                bg=BG,
                fg=INK,
                selectcolor=PANEL,
                activebackground=BG,
                activeforeground=MINT,
            )
            c.pack(side="left")
            self.settings.append(c)
        controls = row()
        button(controls, "Send", self.send, True)
        button(controls, "Interrupt · Esc", self.interrupt)
        self.toggle = button(controls, "Start voice", self.microphone)
        self.entry = tk.Entry(
            controls, bg=PANEL, fg=INK, insertbackground=MINT, relief="flat"
        )
        self.entry.pack(fill="x", expand=True, ipady=10, padx=(0, 8))
        self.entry.focus_set()
        self.entry.bind("<Return>", lambda e: self.send())
        root.bind("<Escape>", lambda e: self.interrupt())
        root.protocol("WM_DELETE_WINDOW", self.close)
        if connect:
            worker(self.connect)
        self.tick()

    def write(self, text, role=None):
        self.chat.configure(state="normal")
        if role:
            self.chat.insert("end", role + "\n", "role")
        self.chat.insert("end", text)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def new(self):
        if self.busy or self.voice:
            self.status.set("Stop voice and finish the current reply first.")
            return
        self.thread = str(uuid.uuid4())
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")

    def connect(self):
        try:
            with httpx.Client(trust_env=False, timeout=5) as client:
                for _ in range(300):
                    try:
                        info = client.get(BASE + "/model").raise_for_status().json()
                        if "qwen3" not in info["available"]:
                            raise RuntimeError("Install Qwen3 and restart Nexus.")
                        self.events.put(("ready", None))
                        return
                    except httpx.ConnectError:
                        if self.process is None:
                            self.events.put(("launch", None))
                        elif not self.process.is_alive():
                            raise RuntimeError(
                                "Local service exited. Check dependencies and port 8137."
                            )
                        time.sleep(1)
                raise TimeoutError("Local service startup timed out.")
        except Exception as e:
            self.events.put(("status", str(e)))

    def idle(self):
        self.status.set(
            (
                "Say “Hey Mini GPT” and your question"
                if self.wake.get()
                else "Listening…"
            )
            if self.voice
            else "Ready · microphone off"
        )

    def microphone(self):
        if self.voice:
            self.voice.close()
            self.voice = self.pending = None
            self.toggle.configure(text="Start voice")
        elif self.ready and not self.busy:
            v = Voice(lambda k, s: self.events.put((k, s, v)))
            self.voice = v
            v.start(self.lang.get(), self.wake.get(), self.barge.get())
            self.toggle.configure(text="Stop voice")
        else:
            return
        for c in self.settings:
            c.configure(state="disabled" if self.voice else "normal")
        self.idle()

    def interrupt(self):
        if self.busy:
            self.cancel.set()
            self.status.set("Interrupting…")

    def send(self, prompt=None):
        if not self.ready or self.busy:
            return
        if prompt is None:
            prompt = self.entry.get().strip()
            if not prompt:
                return
            self.entry.delete(0, "end")
        self.busy = True
        self.cancel = threading.Event()
        if self.voice:
            self.voice.waiting.set()
            self.voice.cancel = self.cancel
        self.write(prompt + "\n\n", "YOU")
        self.write("", "NEXUS")
        self.status.set("Generating locally…")
        worker(
            self.answer,
            dict(
                thread=self.thread,
                prompt=prompt,
                language=self.lang.get(),
                limit=160,
                online=False,
            ),
            self.voice,
            self.cancel,
        )

    def answer(self, body, voice, cancel):
        error = ""
        try:
            parts = []
            with httpx.Client(timeout=240, trust_env=False) as client:
                with client.stream("POST", BASE + "/assistant", json=body) as response:
                    response.raise_for_status()
                    for chunk in response.iter_text():
                        if cancel.is_set():
                            break
                        parts.append(chunk)
                        self.events.put(("text", chunk))
            if voice:
                voice.say("".join(parts), cancel)
        except Exception as e:
            error = str(e)
        finally:
            self.events.put(("done", error))

    def tick(self):
        while not self.events.empty():
            k, s, *source = self.events.get()
            if source and source[0] is not self.voice:
                continue
            if k == "launch" and self.process is None:
                self.process = mp.Process(target=serve, daemon=True)
                self.process.start()
            elif k == "ready":
                self.ready = True
                self.idle()
            elif k == "status":
                self.status.set(s)
            elif k == "idle" and not self.busy:
                self.idle()
            elif k == "mic_error":
                self.microphone()
                self.status.set(s)
            elif k == "spoken":
                if self.busy:
                    self.pending = s
                else:
                    self.send(s)
            elif k == "text":
                self.write(s)
            elif k == "done":
                self.busy = False
                self.write("\n\n")
                if self.voice:
                    self.voice.waiting.clear()
                self.idle()
                if s:
                    self.status.set(s)
                if self.pending:
                    prompt, self.pending = self.pending, None
                    self.send(prompt)
        self.levels.append(self.voice.level if self.voice else 0)
        self.meter.delete("all")
        for i, x in enumerate(self.levels):
            h = 1 + 15 * x
            self.meter.create_line(
                i * 4,
                18 - h,
                i * 4,
                18 + h,
                width=2,
                fill=MINT if self.voice else "#64708d",
            )
        self.root.after(40, self.tick)

    def close(self):
        self.cancel.set()
        if self.voice:
            self.voice.close()
        if self.process and self.process.is_alive():
            self.process.terminate()
        self.root.destroy()


if __name__ == "__main__":
    Desktop(tk.Tk()).root.mainloop()
