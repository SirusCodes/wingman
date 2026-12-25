from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from functools import lru_cache
import json
import os
from typing import Any
from langchain_cloudflare import ChatCloudflareWorkersAI
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.agents.middleware import (
    ToolCallLimitMiddleware,
    ModelRequest,
    dynamic_prompt,
    AgentMiddleware,
    hook_config,
    SummarizationMiddleware,
)
from langchain_core.documents import Document
from langchain_milvus import Milvus
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langchain_core.prompts import PromptTemplate


from . import tools
from src.store import get_vector_store


@lru_cache(maxsize=8)
def _load_system_prompt(prompt_path: str, admin_name: str) -> str:
    return PromptTemplate.from_file(
        prompt_path, partial_variables={"admin_name": admin_name}
    ).format()


def _extract_cached_input_tokens(token_usage: dict[str, Any]) -> int | None:
    details = token_usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    if token_usage.get("cached_tokens") is not None:
        return int(token_usage["cached_tokens"])
    return None


def _build_usage_metadata(token_usage: dict[str, Any]) -> UsageMetadata:
    input_tokens = int(token_usage.get("prompt_tokens", 0))
    output_tokens = int(token_usage.get("completion_tokens", 0))
    usage_metadata: UsageMetadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(
            token_usage.get("total_tokens", input_tokens + output_tokens)
        ),
    }
    cached_tokens = _extract_cached_input_tokens(token_usage)
    if cached_tokens is not None:
        usage_metadata["input_token_details"] = {"cache_read": cached_tokens}
    return usage_metadata


class PromptCachingCloudflareChatModel(ChatCloudflareWorkersAI):
    """Preserve prompt-cache usage details and streamed tool calls on ChatCloudflareWorkersAI."""

    def _create_chat_result(
        self,
        response: dict[str, Any],
        response_headers: Mapping[str, str] | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(
            response, response_headers=response_headers
        )
        token_usage = (result.llm_output or {}).get("token_usage") or {}
        if isinstance(token_usage, dict) and result.generations:
            cached_tokens = _extract_cached_input_tokens(token_usage)
            message = result.generations[0].message
            if (
                cached_tokens is not None
                and isinstance(message, AIMessage)
                and message.usage_metadata is not None
            ):
                message.usage_metadata["input_token_details"] = {
                    "cache_read": cached_tokens
                }
        return result

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = self._translate_params_for_model({**params, **kwargs, "stream": True})
        payload = self._create_request_payload(message_dicts, params)
        api_url = self._get_api_url()
        latest_usage: dict[str, Any] | None = None

        async with self.async_client.stream(
            "POST", api_url, json=self._rest_body(payload)
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                if not line_str or line_str.startswith("data: [DONE]"):
                    continue
                if line_str.startswith("data: "):
                    line_str = line_str[6:]
                try:
                    chunk = json.loads(line_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue

                if isinstance(chunk.get("usage"), dict):
                    latest_usage = chunk["usage"]

                text = ""
                tool_call_chunks: list[dict[str, Any]] = []

                if "choices" in chunk and isinstance(chunk["choices"], list):
                    if not chunk["choices"]:
                        continue
                    choice = chunk["choices"][0] or {}
                    delta = choice.get("delta") or choice.get("message") or {}
                    text = delta.get("content") or ""
                    for idx, raw_tc in enumerate(delta.get("tool_calls") or []):
                        if not isinstance(raw_tc, dict):
                            continue
                        fn = raw_tc.get("function") or {}
                        tool_call_chunks.append(
                            {
                                "name": fn.get("name"),
                                "args": fn.get("arguments"),
                                "id": raw_tc.get("id"),
                                "index": raw_tc.get("index", idx),
                                "type": "tool_call_chunk",
                            }
                        )
                    if text or tool_call_chunks:
                        pass
                    elif delta and set(delta.keys()) - {"role", "content"}:
                        print(f"[cf-stream] unhandled delta: {delta!r}")
                elif "streamed_data" in chunk and isinstance(
                    chunk["streamed_data"], list
                ):
                    for sc in chunk["streamed_data"]:
                        if not isinstance(sc, dict):
                            continue
                        if isinstance(sc.get("usage"), dict):
                            latest_usage = sc["usage"]
                        sc_text = sc.get("response") or ""
                        if sc_text:
                            gen = ChatGenerationChunk(
                                message=AIMessageChunk(content=sc_text)
                            )
                            if run_manager:
                                await run_manager.on_llm_new_token(
                                    token=gen.text, chunk=gen
                                )
                            yield gen
                    continue
                else:
                    text = chunk.get("response") or ""

                if text or tool_call_chunks:
                    gen = ChatGenerationChunk(
                        message=AIMessageChunk(
                            content=text,
                            tool_call_chunks=tool_call_chunks,  # type: ignore[arg-type]
                        )
                    )
                    if run_manager:
                        await run_manager.on_llm_new_token(token=gen.text, chunk=gen)
                    yield gen

        if latest_usage:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    usage_metadata=_build_usage_metadata(latest_usage),
                ),
                generation_info={"usage": latest_usage},
            )


@dynamic_prompt
def system_prompt(request: ModelRequest[tools.Context]) -> str:
    context = request.runtime.context
    admin_name = (
        context.get("admin_name", "Admin") if isinstance(context, dict) else "Admin"
    )

    return _load_system_prompt(os.environ["SYSTEM_PROMPT_PATH"], admin_name)


class ChatCache(AgentMiddleware[Any, tools.Context]):
    def __init__(self, vector_store: Milvus):
        self.vector_store = vector_store

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        if not messages:
            return

        last_message = messages[-1]
        if not isinstance(last_message, HumanMessage):
            return

        if (
            self.vector_store.client is None
            or not self.vector_store.client.has_collection(
                self.vector_store.collection_name
            )
        ):
            return

        query = last_message.content
        if not isinstance(query, str):
            return
        # Check if the same query has been asked before
        results = self.vector_store.similarity_search_with_relevance_scores(query, k=1)
        if not results or results[0][1] < 0.7:  # Use cache only if similarity is high
            print("Cache miss.", results)
            return

        print(f"Cache hit! Similarity score: {results[0][1]}", results[0][0].metadata)
        cached_response_json = results[0][0].metadata.get("response")
        if not cached_response_json:
            return

        # Deserialize the cached response and reconstruct the AIMessage
        try:
            response_dict = json.loads(cached_response_json)
            cached_message = AIMessage(**response_dict)
            setattr(cached_message, "metadata", {"cached": True})
        except Exception as e:
            print(f"Failed to deserialize cached response: {e}")
            return

        messages.append(cached_message)
        return {
            "messages": messages,
            "jump_to": "end",
        }

    def after_model(self, state, runtime) -> None:
        messages = state.get("messages", [])
        if not messages:
            return

        last_message = messages[-1]
        if not isinstance(last_message, AIMessage):
            return

        response = last_message

        raw_metadata = getattr(response, "metadata", None)
        if isinstance(raw_metadata, dict) and raw_metadata.get("cached"):
            print("Response is from cache, not caching again.")
            return

        if response.tool_calls or response.invalid_tool_calls:
            print("Skipping cache for tool-call-only AI message.")
            return

        human_messages = [msg.text for msg in messages if isinstance(msg, HumanMessage)]

        if not human_messages:
            return

        doc = Document(
            page_content="\n\n".join(human_messages),
            metadata={"response": response.model_dump_json()},
        )
        self.vector_store.add_documents([doc])


@asynccontextmanager
async def get_agent(thread_id: str | None = None):
    chat_model = PromptCachingCloudflareChatModel(
        model_name=os.getenv("CF_CHAT_MODEL", "@cf/google/gemma-4-26b-a4b-it"),
        temperature=0.7,
        session_id=thread_id,
    )

    async with AsyncPostgresSaver.from_conn_string(
        os.environ["POSTGRES_URL"]
    ) as checkpointer:
        await checkpointer.setup()
        middleware: list[AgentMiddleware[Any, tools.Context]] = [
            system_prompt,
            ToolCallLimitMiddleware(thread_limit=20, run_limit=3),
            ChatCache(get_vector_store(collection_name="chat_cache")),
            SummarizationMiddleware(
                model=init_chat_model("google_genai:gemma-3-27b-it", temperature=0.7),
                trigger=("tokens", 4000),
            ),
        ]
        agent = create_agent(
            model=chat_model,
            tools=tools.get_all(),
            context_schema=tools.Context,
            middleware=middleware,
            checkpointer=checkpointer,
        )

        yield agent
