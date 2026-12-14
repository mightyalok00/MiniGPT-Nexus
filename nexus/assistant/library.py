"""Local SQLite library and opt-in preference memory."""

import sqlite3
import os
import re
import io
import hashlib
from contextlib import closing
from pathlib import Path

DB = (
    os.getenv("NEXUS_TEST_LIBRARY", "ui-library.sqlite3")
    if os.getenv("MINIGPT_TEST")
    else str(Path(os.getenv("NEXUS_STATE", ".")) / "library.sqlite3")
)


def query(sql, params=()):
    with closing(sqlite3.connect(DB, timeout=8)) as c, c:
        return c.execute(sql, params).fetchall()


query("CREATE TABLE IF NOT EXISTS prefs(k TEXT PRIMARY KEY,v TEXT)")
query(
    "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(name,part,body,tokenize='porter unicode61')"
)


def pref(k):
    rows = query("SELECT v FROM prefs WHERE k=?", (k,))
    return rows[0][0] if rows else ""


def save(k, v):
    query("INSERT OR REPLACE INTO prefs VALUES(?,?)", (k, v))


def index(name, raw):
    if len(raw) > 10 * 1024**2:
        raise ValueError("File exceeds 10 MB")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        r = PdfReader(io.BytesIO(raw))
        if len(r.pages) > 200:
            raise ValueError("Use a PDF with at most 200 pages")
        text = "\n".join(p.extract_text() or "" for p in r.pages)
    elif suffix == ".docx":
        from docx import Document
        from zipfile import ZipFile

        if sum(f.file_size for f in ZipFile(io.BytesIO(raw)).infolist()) > 30000000:
            raise ValueError("DOCX too large")
        d = Document(io.BytesIO(raw))
        text = (
            "\n".join(p.text for p in d.paragraphs)
            + "\n"
            + "\n".join(
                " ".join(c.text for c in row.cells)
                for table in d.tables
                for row in table.rows
            )
        )
    elif suffix in (".txt", ".md", ".csv"):
        text = raw.decode("utf-8-sig")
    else:
        raise ValueError("Unsupported file")
    if not text.strip() or len(text) > 2000000:
        raise ValueError("Use a text-based file with up to 2 million characters")
    with closing(sqlite3.connect(DB)) as c, c:
        c.execute("DELETE FROM docs WHERE name=?", (name,))
        c.executemany(
            "INSERT INTO docs(name,part,body) VALUES(?,?,?)",
            (
                (name, i // 900 + 1, text[i : i + 1050])
                for i in range(0, len(text), 900)
            ),
        )


def retrieve(q, name):
    summary = bool(
        re.fullmatch(
            r"(?:please )?(?:summari[sz]e(?: (?:this|the))?(?: (?:document|file|text|pdf))?|(?:give me |list )?(?:the )?(?:key points|main points|summary|overview|tldr)(?: of (?:this|the) (?:file|document))?)",
            q.casefold().strip(" !.?"),
        )
    )
    if summary:
        rows = query(
            "SELECT part,body FROM docs WHERE name=? ORDER BY CAST(part AS INT) LIMIT 3",
            (name,),
        )
    else:
        ignored = set(
            "what where when who which why how document summarize this the about does and are from that tell for was can you with file give please find show there say says".split()
        )
        words = list(
            dict.fromkeys(
                w
                for w in re.findall(r"[\w\u0900-\u097f]+", q.casefold())
                if (len(w) > 1 or w.isdigit()) and w not in ignored
            )
        )
        rows = []
        if words:
            expr = " OR ".join('"' + w + '"' for w in words[:20])
            rows = query(
                "SELECT part,body FROM docs WHERE docs MATCH ? AND name=? ORDER BY rank LIMIT 3",
                (expr, name),
            )
    if not rows:
        return "", ""
    return "\n".join(
        f"Excerpt {i}\n{s}" for i, s in rows
    ), "\n\nLocal source · " + name + " · excerpts " + ", ".join(
        str(i) for i, _ in rows
    )


# User-approved profile facts and corrected answers stay on this workstation.
query("""CREATE TABLE IF NOT EXISTS notes(
id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT UNIQUE NOT NULL,
body TEXT NOT NULL, correction INTEGER NOT NULL DEFAULT 0)""")


def remember(topic, body, correction=False):
    topic = " ".join(topic.strip().casefold().split()).rstrip(" ?!.")
    body = body.strip()
    if not topic or not body or len(topic) > 5000 or len(body) > 1200:
        raise ValueError("Enter a topic and a note of up to 1,200 characters.")
    query(
        """INSERT INTO notes(topic,body,correction) VALUES (?,?,?)
          ON CONFLICT(topic) DO UPDATE SET body=excluded.body, correction=excluded.correction""",
        (topic, body, int(correction)),
    )


def notes():
    return query("SELECT id,topic,body,correction FROM notes ORDER BY id DESC")


def keys(q):
    ignored = set(
        "what when where which then there does have this that those them please tell give about earlier last chat from your with into could should would remember said some more again saved search मेरा क्या मुझे बताओ".split()
    )
    return {
        w
        for w in re.findall(r"[\w\u0900-\u097F]+", q.casefold())
        if len(w) >= 3 and w not in ignored
    }


def personal(q, con, thread, recall):
    normalized = " ".join(q.casefold().split()).rstrip(" ?!.")
    terms = keys(q)
    ranked = []
    for i, topic, body, correction in notes():
        if correction and normalized == topic:
            return body, ""
        overlap = terms & keys(topic + " " + body)
        if correction and not (terms & keys(topic)):
            continue
        ranked.append((len(overlap), i, topic, body))
    parts = [
        "Saved note · " + t[:100] + " = " + v[:400]
        for _, _, t, v in sorted(ranked, reverse=True)[:5]
    ]
    if recall and terms:
        matches = []
        for p, a in con.execute(
            "SELECT prompt,answer FROM turns WHERE thread<>? ORDER BY id DESC LIMIT 300",
            (thread,),
        ):
            common = terms & keys(p)
            if not common or (len(terms) > 2 and len(common) < 2):
                continue
            if "https://" in a or "Local source ·" in a or "Earlier local chats" in a:
                continue
            matches.append((len(common) / max(1, len(keys(p) | terms)), p, a))
        if matches:
            _, p, a = max(matches, key=lambda m: m[0])
            parts.insert(
                0,
                "Possibly relevant past exchange, not verified. User asked "
                + p[:160]
                + " and assistant replied "
                + a[:300],
            )
    parts.append(pref("preferences"))
    return None, "\n".join(parts)


query("CREATE TABLE IF NOT EXISTS votes (key TEXT PRIMARY KEY, rating INTEGER)")
query(
    "CREATE TABLE IF NOT EXISTS approved (note INTEGER PRIMARY KEY, digest TEXT NOT NULL)"
)


def digest(q, a):
    return hashlib.sha256((q + "\0" + a).encode()).hexdigest()


def reviewed():
    return [
        (q, a)
        for q, a, d in query(
            "SELECT topic,body,digest FROM notes JOIN approved ON notes.id=approved.note WHERE correction=1"
        )
        if digest(q, a) == d
    ]


def across(question):
    terms = sorted(keys(question))[:20]
    if not terms:
        return "", ""
    expr = " OR ".join('"' + w + '"' for w in terms)
    rows = query(
        "SELECT name,part,body FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 20",
        (expr,),
    )
    best = {}
    for name, part, body in rows:
        best.setdefault(name, (part, body))
    selected = list(best.items())[:3]
    return "\n".join(
        f"[{i}] {name} excerpt {part}\n{body[:720]}"
        for i, (name, (part, body)) in enumerate(selected, 1)
    ), "\n\nLocal excerpts · " + ", ".join(
        f"[{i}] {name} #{part}" for i, (name, (part, _)) in enumerate(selected, 1)
    )
