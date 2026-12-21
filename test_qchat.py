import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import qchat


class ChatTests(unittest.TestCase):
    def test_session(self):
        requests = []

        def answer(messages, args, model):
            requests.append((model, args.think, messages))
            if len(requests) == 4:
                raise ValueError("unavailable")
            return str(len(requests))

        commands = ["hello", "/model 4b", "second", "/think on", "/retry 9b",
                    "/retry broken", "/context", "third", "/exit"]
        output = io.StringIO()
        with patch("sys.argv", ["qchat"]), patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", side_effect=commands), patch("qchat.chat", answer), \
                patch("qchat.enable_completion"), redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(qchat.main(), 0)
        self.assertIn("input left", output.getvalue())
        self.assertEqual(requests[1][:2], ("qwen3.5:4b", False))
        self.assertEqual(requests[2][:2], ("qwen3.5:9b", True))
        self.assertEqual(requests[1][2], requests[2][2])
        self.assertEqual(requests[-1][0], "qwen3.5:4b")
        self.assertEqual([m["content"] for m in requests[-1][2][-5:]],
                         ["hello", "1", "second", "3", "third"])

    def test_completion_and_review(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root, "sample code.py")
            file.write_text("first\nsecond")
            self.assertEqual(list(qchat.completions(f"compare @one @{root}/sam")),
                             [f'compare @one @"{file}"'])
            review = qchat.expand(f'/review @"{file}"', 100)
            self.assertIn("file:line", review)
            self.assertIn("1: first\n2: second", review)
            with self.assertRaises(ValueError):
                qchat.expand("/review", 100)

    def test_transcript(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            path = Path(root, "chat.json")
            history = [dict(role="user", content="@missing"), dict(role="assistant", content="ok")]
            restored = []
            qchat.transcript("/save", path, history)
            qchat.transcript("/load", path, restored)
            self.assertEqual(history, restored)
            with self.assertRaises(FileExistsError):
                qchat.transcript("/save", path, history)
            path.write_text('[{"role":"system","content":"bad"},{}]')
            with self.assertRaises(ValueError):
                qchat.transcript("/load", path, restored)
            self.assertEqual(history, restored)
