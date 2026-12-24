"""Exercise local model discovery, request boundaries and Glimmer's native format."""

import sys, unittest
from contextlib import asynccontextmanager
import json
from unittest.mock import patch
from pathlib import Path
import httpx2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import serve
import chat
from pydantic import ValidationError
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class LocalAPI(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        def path(name):
            return hf_hub_download(serve.REPO, name, revision=serve.TARGET_REV, local_files_only=True)

        serve.tokenizer = Tokenizer.from_file(path("tokenizer.json")).compile()

    def test_maximum_budget_without_implicit_truncation(self):
        self.assertTrue(hasattr(serve, "budget"))
        self.assertEqual(serve.budget(262143, None), 1)
        self.assertEqual(serve.budget(262016, 128), 128)
        self.assertEqual(serve.budget(19, None), 16384)
        self.assertEqual(serve.budget(5, 20000), 20000)
        for n, limit in [(262144, None), (262142, 3), (262145, 1)]:
            with self.assertRaises(serve.HTTPException) as exc:
                serve.budget(n, limit)
            self.assertEqual(exc.exception.status_code, 400)

    async def test_real_api_model_discovery_and_excess_budget(self):
        t = httpx2.ASGITransport(app=serve.app)
        async with httpx2.AsyncClient(transport=t, base_url="http://127.0.0.1") as client:
            models = (await client.get("/v1/models")).json()["data"]
            info = (await client.get("/v1/models/glimmer-1.5")).json()
            self.assertEqual(models, [info])
            self.assertEqual(info["context_length"], 262144)
            self.assertEqual((await client.get("/health")).status_code, 200)
            self.assertEqual(
                (await client.get("/health", headers={"Host": "example.org"})).status_code, 400
            )
            serve.template = None
            for name in ("max_tokens", "max_completion_tokens"):
                resp = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hello"}], name: 262144},
                )
                self.assertEqual(resp.status_code, 400)
                self.assertIn("262144", resp.text)
        self.assertEqual(serve.weights.cache_info().currsize, 0)

    async def test_progress_comments_during_streaming_do_not_count_as_tokens(self):
        @asynccontextmanager
        async def no_weights():
            yield None, None

        def tiny_reply(*a, **kw):
            kw["prefix"]["reused"] = 0
            yield []
            yield []
            yield [serve.tokenizer.encode("42", add_special_tokens=False).ids[0]]

        with (
            patch.object(serve, "resident_weights", no_weights),
            patch.object(serve, "generate", tiny_reply),
            patch.object(serve, "prefix", {}),
            patch.object(serve, "KEEPALIVE_SECONDS", 0, create=True),
            patch.object(serve, "template", None, create=True),
        ):
            t = httpx2.ASGITransport(app=serve.app)
            async with httpx2.AsyncClient(transport=t, base_url="http://127.0.0.1") as client:
                health = (await client.get("/health")).json()
                self.assertIs(health.get("loaded"), False)
                self.assertIs(health.get("busy"), False)
                data = dict(messages=[dict(role="user", content="Hi")], max_tokens=1)
                resp = await client.post(
                    "/v1/chat/completions",
                    json={**data, "stream": True, "stream_options": {"include_usage": True}},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.text.count(": reading prompt\n\n"), 2)
                parts = [
                    json.loads(line[6:])
                    for line in resp.text.splitlines()
                    if line.startswith("data: {")
                ]
                self.assertEqual(parts[-1]["usage"]["completion_tokens"], 1)
                self.assertEqual(parts[1]["choices"][0]["delta"], {"content": "42"})
                self.assertTrue(resp.text.endswith("data: [DONE]\n\n"))
                plain = (await client.post("/v1/chat/completions", json=data)).json()
                self.assertEqual(plain["choices"][0]["message"]["content"], "42")
                self.assertEqual(plain["usage"], parts[-1]["usage"])

    async def test_reports_cache_use_from_the_selected_turn_under_the_server_lock(self):
        @asynccontextmanager
        async def no_weights():
            yield None, None

        selected = {}

        def select(active, ids, budget):
            self.assertTrue(serve.gpu.locked())
            self.assertEqual(budget, 1)
            return selected

        def tiny_reply(*args, **kw):
            self.assertIs(kw["prefix"], selected)
            selected["reused"] = 4
            yield [serve.tokenizer.encode("42", add_special_tokens=False).ids[0]]

        with (
            patch.object(serve, "resident_weights", no_weights),
            patch.object(serve, "generate", tiny_reply),
            patch.object(serve.conversations, "select", side_effect=select) as choose,
            patch.object(serve, "template", None, create=True),
        ):
            transport = httpx2.ASGITransport(app=serve.app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 4)
            choose.assert_called_once()

    def test_invalid_json_schema_rejected_locally(self):
        with self.assertRaises(ValidationError):
            chat.Chat(
                messages=[{"role": "user", "content": "ok"}],
                response_format={"type": "json_schema", "json_schema": {"schema": {"type": "invalid"}}},
            )

    def test_diff_candidates_prioritize_recent_tool_outputs(self):
        self.assertTrue(hasattr(chat, "patch_sources"))
        req = chat.Chat(
            messages=[
                {"role": "system", "content": "Never copy\nthese lines."},
                {
                    "role": "tool",
                    "content": [{"type": "text", "text": "abc\n"}, {"type": "text", "text": "def"}],
                },
            ]
        )
        sources = [serve.tokenizer.decode(ids) for ids in chat.patch_sources(req, serve.tokenizer)]
        self.assertEqual(sources, [" abc\n def", "-abc\n-def", "+abc\n+def"])
