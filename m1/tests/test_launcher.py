"""The launcher's public behavior is independent of developer trial settings."""

import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Launcher(unittest.TestCase):
    def run_cli(self, *args):
        exe = ROOT / "run-m1"
        self.assertTrue(os.access(exe, os.X_OK), "No executable M1 launcher")
        env = dict(os.environ, BAR_WIDTH="51", GLIMMER_CONTEXT="1024", BAR_STRAY="1")
        return subprocess.run(
            [exe, *args], capture_output=True, text=True, env=env, cwd="/tmp", timeout=20
        )

    def test_native_context_and_offline(self):
        p = self.run_cli("--show")
        self.assertEqual(p.returncode, 0, p.stderr)
        settings = json.loads(p.stdout)
        self.assertEqual(int(settings["GLIMMER_CONTEXT"]), 262144)
        self.assertEqual(int(settings["PORT"]), 8000)
        self.assertEqual(settings["HF_HUB_OFFLINE"], "1")
        self.assertNotEqual(int(settings["BAR_WIDTH"]), 51)
        self.assertNotIn("BAR_STRAY", settings)

    def test_validated_port_and_no_edit_store(self):
        self.assertNotEqual(self.run_cli("--show", "--port", "65536").returncode, 0)
        p = self.run_cli("--show", "--port", "8101", "--no-edit-history")
        self.assertEqual(p.returncode, 0, p.stderr)
        cfg = json.loads(p.stdout)
        self.assertEqual(int(cfg["PORT"]), 8101)
        self.assertEqual(int(cfg["BAR_ARCHIVE_AT"]), 0)
        self.assertEqual(int(cfg["BAR_PARK_AT"]), 0)

    def test_history_settings_are_independent(self):
        normal = json.loads(self.run_cli("--show").stdout)
        small = json.loads(self.run_cli("--show", "--single-chat").stdout)
        self.assertEqual(int(normal["BAR_PARK_AT"]), 32768)
        self.assertEqual(int(small["BAR_PARK_AT"]), 0)
        self.assertEqual(normal["BAR_ARCHIVE_AT"], small["BAR_ARCHIVE_AT"])

    def test_support_compatible_invocation(self):
        p = self.run_cli("--context", "256k", "--show")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(int(json.loads(p.stdout)["GLIMMER_CONTEXT"]), 262144)
