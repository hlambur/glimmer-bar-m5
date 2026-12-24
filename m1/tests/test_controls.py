"""The server controls belong to this project and this login session only."""

import os
import plistlib
from contextlib import redirect_stdout
from io import StringIO
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Controls(unittest.TestCase):
    def test_service_belongs_to_this_folder_without_login_hook(self):
        cli = ROOT / "glimmer"
        self.assertTrue(os.access(cli, os.X_OK), "No local start and stop commands available")
        result = subprocess.run([cli, "config"], capture_output=True, cwd="/tmp", timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        service = plistlib.loads(result.stdout)
        home = Path.home() / "Library" / "Application Support" / "Glimmer M1 Max"
        self.assertEqual(service["ProgramArguments"], [str(home / "run-m1")])
        self.assertEqual(service["WorkingDirectory"], str(home))
        self.assertTrue(service["RunAtLoad"])
        self.assertFalse(service.get("KeepAlive"))
        self.assertEqual(Path(service["StandardErrorPath"]).parent, home / ".run")
        self.assertNotIn("StartInterval", service)
        self.assertNotIn("StartCalendarInterval", service)
        self.assertNotIn("EnvironmentVariables", service)

    def test_report_loaded_or_loading_and_active_prompt(self):
        ns = runpy.run_path(str(ROOT / "glimmer"))
        self.assertIn("health", ns)
        for loaded, busy, label in [
            (False, False, "first chat"),
            (True, False, "loaded"),
            (True, True, "busy"),
        ]:
            with (
                patch.dict(
                    ns["check"].__globals__,
                    {
                        "job_state": lambda: "running",
                        "health": lambda: {"loaded": loaded, "busy": busy},
                        "progress": lambda: None,
                    },
                ),
                redirect_stdout(StringIO()) as text,
            ):
                ns["check"]()
            self.assertIn(label, text.getvalue())

    def test_stop_waits_for_launchd_to_release_the_label_before_a_restart(self):
        ns = runpy.run_path(str(ROOT / "glimmer"))
        state = Mock(side_effect=["running", "SIGTERMed", "not running", None])
        with (
            patch.dict(ns["stop"].__globals__, {"job_state": state, "health": lambda: None}),
            patch("subprocess.run") as run,
            patch("time.sleep"),
            redirect_stdout(StringIO()) as output,
        ):
            ns["stop"]()
        self.assertEqual(state.call_count, 4)
        run.assert_called_once_with(["/bin/launchctl", "bootout", ns["JOB"]], check=True)
        self.assertIn("Stopped", output.getvalue())

    def test_setup_offline_also_disables_package_downloads(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            (dest / "setup").write_bytes((ROOT / "setup").read_bytes())
            py = dest / ".venv/bin/python"
            py.parent.mkdir(parents=True)
            py.write_text('#!/bin/sh\necho "$@"\n')
            py.chmod(0o700)
            uv = dest / "uv"
            uv.write_text('#!/bin/sh\necho "$@"\n')
            uv.chmod(0o700)
            res = subprocess.run(
                ["/bin/sh", "setup", "--offline", "--quick"],
                cwd=temp,
                env={"PATH": f"{temp}:/bin:/usr/bin"},
                capture_output=True,
                check=True,
                text=True,
            )
            sync, weights = res.stdout.splitlines()
            self.assertIn("--offline", sync.split())
            self.assertEqual(weights, "weights.py --offline --quick")

    def test_status_can_show_prefill_while_gpu_is_occupied(self):
        ns = runpy.run_path(str(ROOT / "glimmer"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text(
                "Reading prompt (262016 tokens, 130000 reused)\n"
                "  196608/262016 tokens (675.420 s, 21.72 GiB peak MLX)\n"
                'INFO: 127.0.0.1 - "GET /health HTTP/1.1" 200 OK\n'
            )
            with patch.dict(
                ns["check"].__globals__,
                {"job_state": lambda: "running", "health": lambda: None, "LOG": path},
            ):
                with redirect_stdout(StringIO()) as text:
                    ns["check"]()
                self.assertIn("196,608", text.getvalue())
                self.assertIn("262,016", text.getvalue())
                self.assertIn("21.72 GiB", text.getvalue())
                with path.open("a") as log:
                    log.write("Read 132016 new tokens in 1400 s\nGenerated 10 tokens\n")
                with redirect_stdout(StringIO()) as text:
                    ns["check"]()
                self.assertNotIn("196,608", text.getvalue())
