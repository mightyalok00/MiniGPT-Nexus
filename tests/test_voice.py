import unittest
from unittest.mock import patch, MagicMock
import sys
import io
import wave
import threading
import numpy as np
from nexus.assistant import voice


class Audio(unittest.TestCase):
    def test_turns(self):
        gate = voice.Segmenter()
        silence = np.zeros(800)
        tone = np.sin(np.arange(800)) * 0.08
        clips = []
        for frame in (
            [silence] * 20
            + [tone] * 2
            + [silence] * 5
            + ([tone] * 6 + [silence] * 15) * 2
        ):
            _, _, clip = gate.feed(frame)
            if clip is not None:
                clips.append(clip)
        self.assertEqual(len(clips), 2)
        self.assertGreater(len(clips[0]), 800 * 20)

    def test_limit(self):
        gate = voice.Segmenter()
        for i in range(400):
            clip = gate.feed(np.sin(np.arange(800)))[2]
        self.assertEqual(len(clip), 320000)

    @patch.object(voice, "recognizer")
    def test_wake(self, model):
        segment = MagicMock()
        model.return_value.transcribe.return_value = ([segment], None)
        segment.text = "ordinary chat"
        self.assertEqual(voice.decode([], "Auto", True), "")
        segment.text = "Hey Mini GPT, hello"
        self.assertEqual(voice.decode([], "English", True), "hello")

    def test_interrupt(self):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(bytes(32000))
        event = threading.Event()
        device = MagicMock()
        out = device.RawOutputStream.return_value.__enter__.return_value
        out.write.side_effect = lambda _: event.set()
        with (
            patch.dict(sys.modules, sounddevice=device),
            patch.object(voice, "speak", return_value=audio.getvalue()),
        ):
            voice.play("hello", event, lambda _: None)
        out.write.assert_called_once()
        out.abort.assert_called_once()

    @unittest.skipUnless(sys.platform == "win32", "Windows UI")
    def test_window(self):
        from nexus import desktop

        root = desktop.tk.Tk()
        root.withdraw()
        app = desktop.Desktop(root, False)
        try:
            app.ready = True
            with patch.object(voice.Voice, "start") as start:
                start.assert_not_called()
                app.microphone()
                start.assert_called_once()
                old = app.voice
                app.microphone()
                self.assertTrue(old.stop.is_set())
                old.emit("spoken", "stale")
                app.tick()
                self.assertFalse(app.busy)
            with patch.object(desktop, "worker") as task:
                app.send("hello")
                self.assertFalse(task.call_args.args[1]["online"])
                app.interrupt()
                self.assertTrue(app.cancel.is_set())
        finally:
            app.close()
