from nexus.assistant.reply_checks import number_only, final_number
from nexus.assistant.reply_checks import OFFLINE, UNCERTAIN, weather_request, unreliable
import hashlib
import sqlite3
import time
import threading
from pathlib import Path
from contextlib import closing
from uuid import UUID
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import PreTrainedTokenizerFast
from nexus.core.model import GPT

app = FastAPI(title="MiniGPT • Local")
lock = threading.Lock()
scratch = Path("chat.pt").is_file() and Path("tokenizer.json").is_file()
tokenizer = (
    PreTrainedTokenizerFast(tokenizer_file="tokenizer.json", model_max_length=512)
    if scratch
    else None
)


def load():
    checkpoint = "mixed.pt" if Path("mixed.pt").exists() else "chat.pt"
    selection = Path("broad/active.txt")
    if selection.exists():
        step = selection.read_text().strip()
        if step in {"500", "1000", "1500", "2000"}:
            checkpoint = f"broad/weights-{step}.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert (
        state["digest"]
        == hashlib.sha256(Path("tokenizer.json").read_bytes()).hexdigest()
    )
    net = GPT()
    net.load_state_dict(state["weights"])
    net.checkpoint = checkpoint
    return net.eval().cuda()


net = load() if scratch else None


@app.get("/model")
def model_info():
    return {
        "checkpoint": net.checkpoint if net else None,
        "assistant": "Qwen3-4B-Instruct-2507 (NF4)",
        "available": [
            n for n in ("qwen3", "qwen") if Path("models", n, "config.json").is_file()
        ]
        + (["minigpt"] if net else []),
        "phase6": True,
        "exact_answers": True,
        "training_format": 3,
        "adapter": brain.serving_adapter.name if brain.serving_adapter else None,
        "loaded": bool(brain.active),
        "active": brain.active,
    }


import os

db = (
    os.getenv("NEXUS_TEST_DB", "ui-test.sqlite3")
    if os.getenv("MINIGPT_TEST")
    else str(Path(os.getenv("NEXUS_STATE", ".")) / "conversations.sqlite3")
)
with closing(sqlite3.connect(db)) as con:
    con.execute(
        "CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, thread TEXT, prompt TEXT, answer TEXT, ms REAL, created TEXT DEFAULT CURRENT_TIMESTAMP)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS weather_memory(thread TEXT PRIMARY KEY, city TEXT)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS by_thread ON turns(thread,id)")


class Request(BaseModel):
    thread: UUID
    prompt: str = Field(min_length=1, max_length=1500, pattern=r"\S")
    temperature: float = Field(default=0, ge=0, le=1.2)
    limit: int = Field(default=40, ge=1, le=128)


@app.get("/threads")
def threads():
    with closing(sqlite3.connect(db)) as con:
        return [
            dict(thread=r[0], title=r[1][:42])
            for r in con.execute(
                "SELECT thread,prompt FROM turns WHERE id IN (SELECT MAX(id) FROM turns GROUP BY thread) ORDER BY id DESC"
            )
        ]


@app.get("/history/{thread}")
def history(thread: UUID):
    with closing(sqlite3.connect(db)) as con:
        return [
            dict(prompt=p, answer=a, ms=m)
            for p, a, m in con.execute(
                "SELECT prompt,answer,ms FROM turns WHERE thread=? ORDER BY id",
                (str(thread),),
            )
        ]


def encode(s):
    return [
        i
        for i in tokenizer.encode(s, add_special_tokens=False, verbose=False)
        if i >= 4
    ]


@app.post("/chat")
def chat(req: Request):
    if net is None:
        raise HTTPException(503, "Train MiniGPT first.")
    with lock, closing(sqlite3.connect(db)) as con:
        start = time.perf_counter()
        tokens = []
        if weather_request(req.prompt):
            answer = OFFLINE
        else:
            ids = []
            rows = con.execute(
                "SELECT prompt,answer FROM turns WHERE thread=? ORDER BY id DESC LIMIT 6",
                (str(req.thread),),
            ).fetchall()
            for p, a in reversed(rows):
                if weather_request(p) or a in (OFFLINE, UNCERTAIN) or unreliable(a):
                    continue
                ids += [2] + encode(p) + [1, 3] + encode(a) + [1]
            ids += [2] + encode(req.prompt.strip())[-509:] + [1, 3]
            tokens = net.generate(ids, req.limit, req.temperature)
            answer = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
            if unreliable(answer):
                answer = UNCERTAIN
                tokens = []

        ms = round(1000 * (time.perf_counter() - start), 2)
        with con:
            con.execute(
                "INSERT INTO turns(thread,prompt,answer,ms) VALUES(?,?,?,?)",
                (str(req.thread), req.prompt, answer, ms),
            )
        return dict(answer=answer, ms=ms, tokens=len(tokens))


from fastapi.responses import StreamingResponse
from nexus.assistant import library
from nexus.assistant.conversation import resolve
from nexus.assistant import brain
from nexus.assistant import live

selection_file = Path("models/candidates/active.txt")
if selection_file.exists() and not os.getenv("NEXUS_BASE_ONLY"):
    folder = selection_file.parent.resolve()
    chosen = (folder / selection_file.read_text(encoding="utf8").strip()).resolve()
    if chosen.parent == folder and (chosen / "adapter_model.safetensors").is_file():
        brain.serving_adapter = chosen
# Load the default model on the main thread before serving Windows requests.
if Path("models/qwen3/model.safetensors").is_file() and not os.getenv(
    "NEXUS_BASE_ONLY"
):
    brain.load("qwen3")

from typing import Literal


class AssistantRequest(BaseModel):
    picture: str = Field(default="", max_length=14000000)
    thread: UUID
    prompt: str = Field(min_length=1, max_length=5000, pattern=r"\S")
    limit: int = Field(default=256, ge=8, le=512)
    temperature: float = Field(default=0, ge=0, le=1.2)
    online: bool = False
    city: str = Field(default="", max_length=75)
    document: str = Field(default="", max_length=300)
    use_memory: bool = True
    search_history: bool = False
    auto_recall: bool = False
    engine: Literal["qwen", "qwen3"] = "qwen3"
    language: Literal["Auto", "English", "Hindi", "Hinglish"] = "Auto"


@app.post("/assistant")
def assistant(req: AssistantRequest):
    def stream():
        start = time.perf_counter()
        with lock, closing(sqlite3.connect(db, timeout=10)) as con:
            q = req.prompt.strip()
            rows = con.execute(
                "SELECT prompt,answer FROM turns WHERE thread=? ORDER BY id DESC LIMIT 6",
                (str(req.thread),),
            ).fetchall()
            history = [
                (p, a)
                for p, a in reversed(rows)
                if a not in (OFFLINE, UNCERTAIN) and not unreliable(a)
            ]
            memory = library.pref("preferences") if req.use_memory else ""
            confirmed = ""
            direct = None
            context = source = ""
            if req.picture:
                import base64
                from nexus.assistant import vision

                memory = ""
                history = []
                try:
                    direct, context = vision.inspect_picture(
                        base64.b64decode(req.picture, validate=True), q, req.language
                    )
                    source = "\n\n*Local image analysis · Check important details against the original.*"
                except Exception:
                    import traceback

                    traceback.print_exc()
                    yield "Could not analyze image. Try PNG, JPG or WebP under 10 MB and 16 megapixels."
                    return
                q = "[Image] " + q
            elif req.document == "::library::":
                context, source = library.across(q)
                if not context:
                    direct = "No matching excerpts. Try a more specific keyword."
                history = []
                memory = ""
            elif req.document:
                history = []
                memory = ""
                context, source = library.retrieve(q, req.document)
                if not context:
                    direct = "No matching passages in that document. Try a specific keyword or ask for a summary."
            elif req.search_history:
                terms = [w for w in q.split() if len(w) > 3][:8]
                if terms:
                    clauses = " OR ".join(
                        ["instr(lower(prompt||' '||answer),lower(?))>0"] * len(terms)
                    )
                    past = con.execute(
                        "SELECT prompt,answer FROM turns WHERE thread<>? AND ("
                        + clauses
                        + ") ORDER BY id DESC LIMIT 3",
                        (str(req.thread), *terms),
                    ).fetchall()
                    context = "\n".join(p[:200] + " " + a[:550] for p, a in past)
                if context:
                    source = "\n\nSource · Earlier local chats"
                else:
                    direct = "No matching earlier chats. Try a specific keyword."
            else:
                saved = con.execute(
                    "SELECT city FROM weather_memory WHERE thread=?", (str(req.thread),)
                ).fetchone()
                remote = (
                    None
                    if q.lower().startswith("remember that ")
                    else live.route(q, req.online)
                )
                if remote is not None:
                    direct, context, source = remote
                elif q.lower().startswith("remember that ") and not req.use_memory:
                    direct = "Personal memory is off. Enable it to save a note."
                elif q.lower().startswith("remember that ") and req.use_memory:
                    fact = q[14:].strip()
                    if 1 <= len(fact) <= 1200:
                        library.remember(fact[:80], fact)
                        direct = "Saved locally. You can edit or delete it in Personal memory."
                    else:
                        direct = "Enter a shorter note (up to 1,200 characters)."
                else:
                    direct, context, source, confirmed = resolve(
                        q, req.online, req.city, rows, saved[0] if saved else ""
                    )
                if direct is None and not context and req.use_memory:
                    corrected, memory = library.personal(
                        q, con, str(req.thread), req.auto_recall
                    )
                    if corrected:
                        direct = corrected + "\n\n*From your saved correction.*"
                if source and context:
                    memory = ""
                    history = []
            if direct is not None:
                answer = direct
            else:
                answer = ""
                question = (
                    "Summarize the supplied webpage. "
                    + q.partition(" ")[2].partition(" ")[2]
                    if q.startswith("/read ")
                    else q
                )
                if req.picture:
                    question = (
                        "Answer from the local vision report and OCR already provided above. Prioritize the extracted text for errors. User question: "
                        + req.prompt
                    )
                compact = not context and number_only(question)
                try:
                    for fragment in brain.generate(
                        question,
                        history,
                        memory,
                        context,
                        req.limit,
                        req.temperature,
                        req.engine,
                        req.language,
                    ):
                        answer += fragment
                        if not compact:
                            yield fragment
                    if compact:
                        answer = final_number(answer)
                        yield answer
                except Exception:
                    import traceback

                    traceback.print_exc()
                    yield "\n\nLocal generation failed. Check the VS Code terminal."
                    return
                if not answer.strip():
                    source = UNCERTAIN
                answer += source
            with con:
                if confirmed:
                    con.execute(
                        "INSERT OR REPLACE INTO weather_memory VALUES(?,?)",
                        (str(req.thread), confirmed),
                    )
                con.execute(
                    "INSERT INTO turns(thread,prompt,answer,ms) VALUES(?,?,?,?)",
                    (
                        str(req.thread),
                        q,
                        answer,
                        round((time.perf_counter() - start) * 1000, 2),
                    ),
                )
            yield answer if direct is not None else source

    return StreamingResponse(stream(), media_type="text/plain")
