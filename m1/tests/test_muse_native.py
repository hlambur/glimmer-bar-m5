"""The first-party quickstart is distinct from Meta's separate GGUF example."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import muse


class Quickstart(unittest.TestCase):
    def test_only_the_requested_limit_may_differ_in_the_diagnostic(self):
        self.assertEqual(muse.command(False), [str(muse.BINARY), "serve"])
        self.assertEqual(muse.command(True), [*muse.command(False), "--context", "262144"])
        untouched = muse.metadata(False, 131072)
        muse.validate(untouched)
        with self.assertRaises(ValueError):
            muse.validate(untouched | dict(command=["muse-inference", "serve", "--concurrency", "1"]))
        with self.assertRaises(ValueError):
            muse.validate(muse.metadata(True, 262144))

    def test_native_prompt_and_limits_are_independent_of_engine_and_previous_output(self):
        standard = list(muse.cases("muse", size=2048))
        optimized = list(muse.cases("m1", size=2048))
        self.assertEqual(len(standard), len(optimized))
        self.assertGreaterEqual(len(standard), 9)
        self.assertEqual([i[:3] for i in standard], [i[:3] for i in optimized])
        for a, b in zip(standard, optimized, strict=True):
            name, _, _, extra, _ = a
            self.assertEqual(extra["model"], "glimmer_1_5")
            self.assertEqual(b[3]["model"], "glimmer-1.5")
            if name.startswith("default_"):
                self.assertNotIn("reasoning_effort", extra)
                self.assertNotIn("reasoning_effort", b[3])
            elif name.startswith("same_template_"):
                self.assertNotIn("reasoning_effort", extra)
                self.assertEqual(b[3]["reasoning_effort"], "xhigh")
            else:
                self.assertEqual(extra.get("reasoning_effort"), "low")
                self.assertEqual(b[3].get("reasoning_effort"), "low")

    def test_two_natural_stop_tasks_keep_default_and_matched_reasoning_distinct(self):
        meta = {case[0]: case for case in muse.cases("muse", size=0)}
        custom = {case[0]: case for case in muse.cases("m1", size=0)}
        for name in ("default_edit", "same_template_edit"):
            self.assertIn(name, meta)
            _, prompt, limit, settings, answers = meta[name]
            self.assertEqual(limit, 1536)
            self.assertEqual(answers, custom[name][-1])
            self.assertEqual(len(answers), 1)
            self.assertIn("def ", answers[0])
            self.assertNotIn(answers[0], prompt[0]["content"])
            self.assertNotIn("reasoning_effort", settings)
        self.assertNotEqual(meta["default_edit"][1], meta["same_template_edit"][1])
        self.assertNotIn("reasoning_effort", custom["default_edit"][3])
        self.assertEqual(custom["same_template_edit"][3]["reasoning_effort"], "xhigh")

    def test_environment_does_not_override_default_apple_kernels(self):
        env = muse.clean(
            {
                "BAR_PREFILL": "256",
                "GLIMMER_CONTEXT": "65536",
                "MUSE_MODEL": "custom",
                "PYTHONHOME": "broken",
                "ET_MLX_ENABLE_HELION_CACHE_KERNELS": "0",
                "PATH": "/bin",
            }
        )
        self.assertEqual(env, {"PATH": "/bin"})

    def test_native_worker_log_confirms_every_model_default_used_by_the_test(self):
        import json

        path = Path("model-cache") / muse.REVISION / "metal-int4-text" / "model.pte"
        settings = dict(
            model_id="glimmer_1_5",
            context=131072,
            default_max_tokens=16384,
            concurrency=4,
            prefix_cache_entries=8,
            prefix_checkpoint_prompt_end="every",
            dflash=True,
            dflash_n_draft=7,
            kv_storage=None,
            helion_attention=True,
            helion_kernels=True,
            device_optimized_linears=True,
            worker="muse_glimmer_batching_worker",
            host="127.0.0.1",
            port=8000,
            reasoning_efforts=["low", "medium", "high", "xhigh"],
        )

        def log(opts, selected=path):
            return f"Model: {selected}\nConfig: {json.dumps(opts)}\n[worker] ready"

        self.assertEqual(muse.worker_config(log(settings))["concurrency"], 4)
        with self.assertRaises(ValueError):
            muse.worker_config(log(settings, Path("other") / "model.pte"))
        for k in settings:
            with self.subTest(key=k), self.assertRaises(ValueError):
                muse.worker_config(log(settings | {k: "modified"}))
