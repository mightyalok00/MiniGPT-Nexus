import os
import tempfile
import importlib
import json
import re
from pathlib import Path
from unittest.mock import patch

os.environ["MINIGPT_TEST"] = "1"
from nexus.assistant import live
from nexus.assistant import library

with tempfile.TemporaryDirectory(dir=".") as tmp:
    library.DB = str(Path(tmp) / "test.db")
    import sqlite3

    with (
        sqlite3.connect("ui-library.sqlite3") as origin,
        sqlite3.connect(library.DB) as dest,
    ):
        for (sql,) in origin.execute(
            "select sql from sqlite_master where name in ('notes','approved','docs','votes')"
        ):
            dest.execute(sql)
    origin.close()
    dest.close()
    library.index("one.txt", b"Orchid launch is in June.")
    library.index("two.txt", b"Orchid launch is in July.")
    text, source = library.across("Orchid launch")
    assert "June" in text and "July" in text and "two.txt" in source
    assert library.retrieve("Where are the iguanas?", "one.txt") == ("", "")
    assert "June" in library.retrieve("Summarize this document", "one.txt")[0]
    assert "June" in library.retrieve("List the main points", "one.txt")[0]
    assert "July" in library.retrieve("Orchid launch", "two.txt")[0]
    library.remember("test", "old", True)
    assert not library.reviewed()
    library.query(
        "INSERT INTO approved VALUES(?,?)", (1, library.digest("test", "old"))
    )
    assert library.reviewed() == [("test", "old")]
    library.remember("test", "edited", True)
    assert not library.reviewed()
    library.query("INSERT INTO votes VALUES(?,?)", ("abc", 0))
    assert not library.reviewed()
with patch(
    "nexus.assistant.live.web",
    return_value=(None, "Search excerpts\n[1] single", "links"),
) as web:
    assert "off" in live.route("/verify sample", False)[0]
    web.assert_not_called()
    assert "Insufficient" in live.route("/verify sample", True)[0]
    web.return_value = (None, "Search excerpts\n[1] A\n[2] B", "links")
    assert "Snippet comparison" in live.route("/verify sample", True)[2]
print(
    "Cross-file matches, approval invalidation, rating isolation and verification routing passed"
)
