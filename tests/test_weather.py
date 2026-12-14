from uuid import uuid4
from unittest.mock import patch
import tempfile
import os
import sqlite3
from contextlib import closing

os.environ.update(MINIGPT_TEST="1", HF_HUB_OFFLINE="1")
from nexus.services import api
from fastapi.testclient import TestClient
from nexus.assistant.reply_checks import OFFLINE, UNCERTAIN, weather_request, unreliable

assert not weather_request("Explain the water cycle")
assert not weather_request("What is weather?")
assert not unreliable("Hello! How can I help?")
assert unreliable(
    "Canada is a popularity of the most popularity of the most popularity of the most popularity of the"
)
with tempfile.TemporaryDirectory(dir=".") as tmp, TestClient(api.app) as client:
    with (
        closing(sqlite3.connect(api.db)) as src,
        closing(sqlite3.connect(tmp + "/test.db")) as dst,
    ):
        src.backup(dst)
    api.db = tmp + "/test.db"

    def ask(q):
        return (
            client.post("/chat", json=dict(prompt=q, thread=thread))
            .raise_for_status()
            .json()["answer"]
        )

    for q in [
        "todays weather",
        "what is todays weather",
        "What's today's weather in Delhi?",
        "Will it rain tomorrow?",
    ]:
        thread = str(uuid4())
        with patch.object(api.net, "generate", side_effect=AssertionError):
            assert ask(q) == OFFLINE
        assert ask("Hello") == "Hello! How can I help?"
        assert ask(q) == OFFLINE
        assert len(client.get("/history/" + thread).json()) == 3
    with patch.object(
        api.net, "generate", return_value=api.encode("the most popularity of " * 5)
    ):
        assert ask("Something else") == UNCERTAIN
    print(
        "Passed fresh and multi-turn weather, history, greeting and repetition checks."
    )
