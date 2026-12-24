"""Packaging and fixture checks. No network, GPU or model downloads."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import run
import verify
from run import launch

ROOT = Path(__file__).resolve().parents[2]


class Launcher(unittest.TestCase):
    def test_clean_launch(self):
        shell = {
            "BAR_WIDTH": "60",
            "GLIMMER_CONTEXT": "2048",
            "GLIMMER_STRAY": "1",
            "PYTHONPATH": "/tmp/extra",
            "HF_HUB_OFFLINE": "1",
        }
        with patch.dict(os.environ, shell, clear=True):
            cmd, settings = launch.command("default", "64k", 8090)
            self.assertEqual(settings["PORT"], "8090")
            self.assertEqual(settings["GLIMMER_CONTEXT"], "65536")
            self.assertEqual(settings["BAR_WIDTH"], "16")
            self.assertNotIn("GLIMMER_STRAY", settings)
            self.assertNotIn("PYTHONPATH", settings)
            self.assertEqual(settings["HF_HUB_OFFLINE"], "1")
            self.assertEqual(Path(cmd[1]), ROOT / "m5/runtime/serve.py")
            self.assertEqual(os.environ["BAR_WIDTH"], "60")

    def test_reference_profile(self):
        env = launch.settings("reference-order", "256k", "8000")
        self.assertEqual(env["GLIMMER_CONTEXT"], "262144")
        self.assertEqual(env["BAR_WIDTH"], "8")
        self.assertEqual(env["BAR_REF_DRAFT"], "1")
        for number in ("0", -1, 65536):
            with self.assertRaises(argparse.ArgumentTypeError):
                launch.port_number(number)

    @unittest.skipUnless((ROOT / ".git").exists(), "Full clone required for baseline")
    def test_original_and_extended_limits(self):
        for name, line in [
            ("64k", "128, 65536"),
            ("256k", 'os.getenv("GLIMMER_CONTEXT", "262144")'),
        ]:
            with tempfile.TemporaryDirectory() as d:
                cmd, env = run.baseline(Path(d), name, 8091)
                self.assertTrue(Path(cmd[1]).is_file())
                self.assertIn(line, (Path(d) / "glimmer.py").read_text())
                self.assertFalse(any(key.startswith("BAR_") for key in env))
                self.assertEqual(env.get("GLIMMER_CONTEXT"), None if name == "64k" else "262144")


class Results(unittest.TestCase):
    def test_upstream_parser_preserves_output(self):
        line = (
            "python: 4 tokens, first text 0.40s, total 1.00s, 5.00 tok/s after first text, stop\n"
        )
        report = "\n  answer\n\n" + line + "second\n" + line
        rows = run.parse_original(report)
        self.assertEqual([r["content"] for r in rows], ["\n  answer\n", "second"])
        self.assertEqual(rows[0]["tokens"], 4)
        with self.assertRaises(ValueError):
            run.parse_original(report[:-1])

    def test_output_hash(self):
        stream = io.StringIO()
        run.save([{"content": "abc\n"}], stream, profile="test")
        val = json.loads(stream.getvalue())
        self.assertEqual(val["profile"], "test")
        self.assertEqual(val["sha256"], run.digest(b"abc\n"))

    def test_reject_duplicate_or_invalid_cache(self):
        row = verify.records("64k/mixed.csv")[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify.grouped([row, row], 65536)
        with self.assertRaisesRegex(ValueError, "Invalid context"):
            verify.grouped([dict(row, cached=row["prompt"])], 65536)

    def test_reject_short_completions(self):
        trial = next(iter(verify.grouped(verify.records("64k/mixed.csv"), 65536).values()))
        verify.check_mixed(trial)
        trial["code"]["tokens"] = "127"
        with self.assertRaisesRegex(ValueError, "Different generation"):
            verify.check_mixed(trial)

    def test_saved_evidence(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify.check_sources()
            verify.check64()
            verify.check256()
            verify.check_steps()


if __name__ == "__main__":
    unittest.main()
