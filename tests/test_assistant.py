"""Run against the isolated verification server."""

import os
import uuid
import io

os.environ["MINIGPT_TEST"] = "1"
from nexus.assistant import library
from docx import Document
from nexus.assistant.lookups import lookup
import httpx

assert lookup("Which is larger, 12 or 2?", False, "")[0] == "12"
assert lookup("Calculate (18 + 6) * 4", False, "")[0] == "96"
assert lookup("/calc 2**999999", False, "")[0].startswith("I couldn't")
assert lookup("/read https://127.0.0.1", True, "")[0].startswith(
    "The live lookup failed"
)
assert "off" in lookup("todays weather", False, "")[0]
library.index("demo.txt", b"The lighthouse key is in the blue box.")
doc = Document()
doc.add_paragraph("The Orchard project has a budget of 713 credits.")
f = io.BytesIO()
doc.save(f)
library.index("orchard.docx", f.getvalue())
assert "713" in library.retrieve("project budget", "orchard.docx")[0]
assert "blue" in library.retrieve("key", "demo.txt")[0]
library.save("preferences", "Prefer short answers.")
assert library.pref("preferences") == "Prefer short answers."
with httpx.Client(base_url="http://127.0.0.1:8141", timeout=240, trust_env=False) as c:

    def ask(q, **kw):
        with c.stream(
            "POST",
            "/assistant",
            json=dict(thread=str(uuid.uuid4()), prompt=q, limit=96, **kw),
        ) as r:
            r.raise_for_status()
            chunks = list(r.iter_text())
            answer = "".join(chunks)
            print(q, answer[:200], len(chunks), flush=True)
            return answer

    assert "713" in ask("What is the Orchard project budget?", document="orchard.docx")
    assert "off" in ask("what is todays weather")
    assert "96" == ask("Calculate (18 + 6) * 4")
    assert (
        "Hello"
        in c.post("/chat", json=dict(thread=str(uuid.uuid4()), prompt="Hello"))
        .raise_for_status()
        .json()["answer"]
    )

    thread = str(uuid.uuid4())

    def turn(prompt, online=False):
        return (
            c.post(
                "/assistant",
                json=dict(thread=thread, prompt=prompt, online=online, limit=64),
            )
            .raise_for_status()
            .text
        )

    assert "off" in turn("todays weather")
    assert "Which city" in turn("yes", True)
    assert "Which city" in turn("yes", True)
    assert "Jaipur" in turn("Jaipur", True)
    assert "Jaipur" in turn("tomorrow?", True)
    assert "off" in turn("weather")
    thread = str(uuid.uuid4())
    assert "Which city" in turn("weather", True)
    assert turn("What is 18 percent of 250?") == "45"
    assert turn("multiply that by 3") == "135"
    assert turn("now subtract 5") == "130"
    assert turn("increase 100 by 15%") == "115"
    assert turn("what is 10 plus 2 times 3?") == "16"
    library.remember("What is the sample alias?", "Cedar", True)
    assert "Cedar" in turn("What is the sample alias?")
    library.remember("What is the sample alias?", "Birch", True)
    assert "Birch" in turn("What is the sample alias?")
    library.query("DELETE FROM notes WHERE topic=?", ("what is the sample alias",))
    assert "off" in turn("latest news about energy")
    print("Correction update and offline routing passed")
    print("Weather context, thread isolation and calculator follow-ups passed.")

    if os.getenv("EXTENDED_TEST"):
        import sqlite3
        from contextlib import closing

        assert "Saved locally" in turn("Remember that my demo project is named Raven")
        result = ask("What is the name of my demo project?")
        assert "raven" in result.casefold(), result
        library.query(
            "DELETE FROM notes WHERE topic=?", ("my demo project is named raven",)
        )
        with closing(sqlite3.connect("ui-test.sqlite3")) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO turns(thread,prompt,answer,ms) VALUES(?,?,?,?)",
                    (
                        str(uuid.uuid4()),
                        "The juniper workshop opens at 6 AM",
                        "Understood",
                        1,
                    ),
                )
        assert "6" in ask("When does the juniper workshop open?", auto_recall=True)
        result = ask("/search solar cells", online=True)
        assert "**Sources**" in result and "https://" in result
        assert "Helsinki" in ask("What is the capital of Finland?", engine="qwen")
        assert "Helsinki" in ask("What is the capital of Finland?", engine="qwen3")
        print("Automatic recall, saved note, search summary and Qwen swaps passed")

print("Assistant integration checks passed.")


with httpx.Client(base_url="http://127.0.0.1:8141", timeout=180, trust_env=False) as c:
    for prompt, expected in [
        (
            "A bus with 23 passengers stops. Six passengers leave and eleven board. How many are aboard? Answer with a number.",
            "28",
        ),
        (
            "A shop sells 3 boxes of 12 pens and gives away 7 pens. How many are left from the 36 after giving away 7? Answer with a number.",
            "29",
        ),
    ]:
        uid = str(uuid.uuid4())
        result = (
            c.post(
                "/assistant",
                json=dict(thread=uid, prompt=prompt, limit=96, use_memory=False),
            )
            .raise_for_status()
            .text
        )
        assert result.strip() == expected, ascii(result)
        assert c.get("/history/" + uid).json()[-1]["answer"].strip() == expected
    print("Number-only response and persisted history passed")
