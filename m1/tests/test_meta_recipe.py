import unittest
from bench import meta


class MetaRecipeTests(unittest.TestCase):
    def test_command_matches_published_default(self):
        self.assertEqual(
            meta.command(False)[1:],
            (
                "-m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "
                "--mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 "
                "--model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "
                "--spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 -ngl 999 -fa on"
            ).split(),
        )

    def test_only_change_for_matched_run_is_context(self):
        self.assertEqual(meta.command(True), meta.command(False) + ["-c", "262144"])
        self.assertIn("/meta-build/bin/llama-server", meta.command(True)[0])

    def test_no_tuning_from_environment(self):
        env = meta.clean(
            {
                "PATH": "a",
                "LLAMA_ARG_PARALLEL": "1",
                "GGML_METAL_X": "1",
                "BAR_X": "1",
                "GLIMMER_CONTEXT": "1",
                "LLAMA_KV_ROWS_X": "1",
            }
        )
        self.assertEqual(env, {"PATH": "a"})


class BaselineGuardTests(unittest.TestCase):
    def setUp(self):
        self.recipe = dict(
            command=["llama-server", *meta.command(False)[1:]],
            llama_cpp=meta.LLAMA,
            model=meta.REV,
            guide=meta.GUIDE,
            context=270336,
            slots=4,
            startup=5,
        )

    def test_auto_and_matched_are_separate(self):
        meta.validate(self.recipe)
        self.recipe.update(command=["llama-server", *meta.command(True)[1:]], context=262144)
        with self.assertRaises(ValueError):
            meta.validate(self.recipe)
        meta.validate(self.recipe, matched=True)

    def test_reject_silent_draft_or_cache_changes(self):
        for change in (
            dict(command=[*self.recipe["command"], "-ctk", "q4_1"]),
            dict(llama_cpp="unknown"),
            dict(model="other"),
            dict(guide=None),
            dict(slots=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                meta.validate(self.recipe | change)

    def test_reject_silently_truncated_prompt(self):
        with self.assertRaises(ValueError):
            meta.validate(self.recipe, length=270337)

    def test_auto_size_does_not_reclassify_recipe(self):
        meta.validate(self.recipe | dict(context=262144), length=258049)
