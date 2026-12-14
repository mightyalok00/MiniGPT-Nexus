"""No GPU, model assets or internet required."""

import unittest, tempfile, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
from nexus.assistant import live, lookups, reply_checks, conversation
from scripts import models


class LocalTests(unittest.TestCase):
    def test_arithmetic(self):
        for expr, result in [
            ("(18+6)*4", "96"),
            ("2^5", "32"),
            ("15//4", "3"),
            ("3-5", "-2"),
        ]:
            with self.subTest(expr=expr):
                self.assertEqual(lookups.calc(expr), result)

    def test_invalid_math(self):
        for expr in ["hello", "2**999", "3/0", "3+"]:
            with self.assertRaises((ValueError, ZeroDivisionError, SyntaxError)):
                lookups.calc(expr)

    def test_percent(self):
        self.assertEqual(conversation.arithmetic("15 percent of 200", ""), "30")
        self.assertEqual(conversation.arithmetic("increase 50 by 10%", ""), "55")

    def test_followup(self):
        self.assertEqual(conversation.arithmetic("add 12 to that", "96"), "108")
        self.assertEqual(conversation.arithmetic("double it", "11"), "22")

    def test_numeric_request(self):
        self.assertTrue(reply_checks.number_only("Answer with a number."))
        self.assertFalse(reply_checks.number_only("Which number is my train?"))

    def test_numeric_result(self):
        self.assertEqual(reply_checks.final_number("Work\n**-2.5**"), "-2.5")
        self.assertEqual(reply_checks.final_number("3 * 8 = 24"), "24")
        for a in ["3 * 8 = 23", "2026 was warm", "1/0 = 3"]:
            self.assertEqual(reply_checks.final_number(a), a)

    def test_offline(self):
        with patch.object(live, "web") as remote:
            for q in ["/verify a public claim", "/news physics", "/search optics"]:
                self.assertIn("off", live.route(q, False)[0])
            remote.assert_not_called()

    def test_weather(self):
        self.assertTrue(reply_checks.weather_request("today's weather"))
        self.assertFalse(reply_checks.weather_request("What is weather?"))

    def test_repetition(self):
        self.assertTrue(reply_checks.unreliable("the same sentence repeated " * 12))

    def test_evaluation_coverage(self):
        from nexus.evaluation.suite import extra_cases

        cases = list(extra_cases())
        self.assertEqual(len(set(q for _, q, _ in cases)), 40)
        self.assertEqual(len(set(k for k, _, _ in cases)), 5)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "asset"
            digest = hashlib.sha256(b"ok").hexdigest()
            self.assertFalse(models.valid(p, digest))
            p.write_bytes(b"ok")
            self.assertTrue(models.valid(p, digest))
            p.write_bytes(b"bad")
            self.assertFalse(models.valid(p, digest))

    def test_manifest(self):
        spec = json.loads(Path("scripts/models.json").read_text())
        self.assertIn("model.safetensors", spec["qwen3"]["files"])
        for entry in spec.values():
            self.assertRegex(entry["revision"], "^[a-f0-9]{40}$")
            for name, digest in entry["files"].items():
                self.assertEqual(Path(name).name, name)
                self.assertRegex(digest, "^[a-f0-9]{64}$")

    def test_bad_download(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(models, "ROOT", Path(tmp)),
            patch("requests.get") as get,
        ):
            (Path(tmp) / "scripts").mkdir()
            (Path(tmp) / "scripts/models.json").write_bytes(
                Path("scripts/models.json").read_bytes()
            )
            get.return_value.__enter__.return_value.iter_content.return_value = [b"bad"]
            with self.assertRaises(SystemExit):
                models.install("qwen3")
            self.assertFalse(
                any(
                    p
                    for p in (Path(tmp) / "models/qwen3").iterdir()
                    if p.suffix != ".part"
                )
            )
