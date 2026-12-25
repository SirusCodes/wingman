import asyncio
import json
import unittest
from unittest.mock import MagicMock

from langchain_core.messages import HumanMessage

from main import TokenCount
from src.agents import (
    PromptCachingCloudflareChatModel,
    _build_usage_metadata,
    _extract_cached_input_tokens,
)


class TestPromptCaching(unittest.TestCase):
    def test_extract_cached_input_tokens(self):
        self.assertEqual(
            _extract_cached_input_tokens(
                {"prompt_tokens_details": {"cached_tokens": 1024}}
            ),
            1024,
        )
        self.assertEqual(
            _extract_cached_input_tokens({"cached_tokens": 256}),
            256,
        )
        self.assertIsNone(
            _extract_cached_input_tokens({"prompt_tokens": 500, "completion_tokens": 50})
        )

    def test_session_id_sets_affinity_header(self):
        model = PromptCachingCloudflareChatModel(
            model_name="@cf/google/gemma-4-26b-a4b-it",
            cloudflare_api_token="test-token",
            cloudflare_account_id="test-account",
            session_id="thread-123",
        )
        self.assertEqual(
            model.async_client.headers.get("x-session-affinity"), "thread-123"
        )

    def test_create_chat_result_preserves_cache_read_usage(self):
        model = PromptCachingCloudflareChatModel(
            model_name="@cf/google/gemma-4-26b-a4b-it",
            cloudflare_api_token="test-token",
            cloudflare_account_id="test-account",
        )
        response = {
            "result": {
                "choices": [{"message": {"content": "Hello from cache!"}}],
                "usage": {
                    "prompt_tokens": 1250,
                    "completion_tokens": 140,
                    "total_tokens": 1390,
                    "prompt_tokens_details": {"cached_tokens": 1024},
                },
            }
        }
        usage = (
            model._create_chat_result(response, response_headers={})
            .generations[0]
            .message.usage_metadata
        )
        self.assertEqual(usage["input_tokens"], 1250)
        self.assertEqual(usage["output_tokens"], 140)
        self.assertEqual(usage["total_tokens"], 1390)
        self.assertEqual(usage["input_token_details"], {"cache_read": 1024})

    def test_build_usage_metadata_with_cache_read(self):
        usage = _build_usage_metadata(
            {
                "prompt_tokens": 1200,
                "completion_tokens": 80,
                "total_tokens": 1280,
                "prompt_tokens_details": {"cached_tokens": 900},
            }
        )
        self.assertEqual(usage["input_token_details"], {"cache_read": 900})

    def test_token_count_serialization_excludes_none(self):
        without_cache = TokenCount(input_tokens=100, output_tokens=20, total_tokens=120)
        self.assertNotIn(
            "cached_input_tokens", without_cache.model_dump(exclude_none=True)
        )
        with_cache = TokenCount(
            input_tokens=1250,
            output_tokens=140,
            total_tokens=1390,
            cached_input_tokens=1024,
        )
        self.assertEqual(
            with_cache.model_dump(exclude_none=True)["cached_input_tokens"], 1024
        )

    def test_astream_preserves_tool_calls_and_deduplicates_usage(self):
        sse_lines = [
            'data: ' + json.dumps({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_1",
                            "function": {"name": "get_data", "arguments": '{"query": "skills"}'},
                        }]
                    }
                }],
                "usage": {
                    "prompt_tokens": 429,
                    "completion_tokens": 0,
                    "total_tokens": 429,
                    "prompt_tokens_details": {"cached_tokens": 384},
                },
            }),
            'data: ' + json.dumps({
                "choices": [],
                "usage": {
                    "prompt_tokens": 429,
                    "completion_tokens": 216,
                    "total_tokens": 645,
                    "prompt_tokens_details": {"cached_tokens": 384},
                },
            }),
            "data: [DONE]",
        ]

        class FakeResponse:
            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                for line in sse_lines:
                    yield line

        class FakeStreamCM:
            async def __aenter__(self):
                return FakeResponse()

            async def __aexit__(self, *args):
                pass

        fake_client = MagicMock()
        fake_client.stream.return_value = FakeStreamCM()

        model = PromptCachingCloudflareChatModel(
            model_name="@cf/google/gemma-4-26b-a4b-it",
            cloudflare_api_token="test-token",
            cloudflare_account_id="test-account",
            async_client=fake_client,
        )

        async def collect():
            agg = None
            async for chunk in model._astream([HumanMessage(content="skills?")]):
                agg = chunk.message if agg is None else agg + chunk.message
            return agg

        merged = asyncio.run(collect())
        self.assertEqual(len(merged.tool_calls), 1)
        self.assertEqual(merged.tool_calls[0]["name"], "get_data")
        self.assertEqual(merged.tool_calls[0]["args"], {"query": "skills"})
        self.assertEqual(merged.usage_metadata["input_tokens"], 429)
        self.assertEqual(merged.usage_metadata["output_tokens"], 216)
        self.assertEqual(merged.usage_metadata["total_tokens"], 645)
        self.assertEqual(merged.usage_metadata["input_token_details"], {"cache_read": 384})


if __name__ == "__main__":
    unittest.main()
