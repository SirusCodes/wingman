from contextlib import asynccontextmanager
import json
import os
from typing import Any
from langchain_cloudflare import ChatCloudflareWorkersAI
from langchain_core.messages import HumanMessage, AIMessage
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


@dynamic_prompt
def system_prompt(request: ModelRequest[tools.Context]) -> str:
    context = request.runtime.context
    admin_name = (
        context.get("admin_name", "Admin") if isinstance(context, dict) else "Admin"
    )

    return PromptTemplate.from_file(
        os.environ["SYSTEM_PROMPT_PATH"], partial_variables={"admin_name": admin_name}
    ).format()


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
async def get_agent():
    chat_model = ChatCloudflareWorkersAI(
        model_name=os.getenv("CF_CHAT_MODEL", "@cf/google/gemma-4-26b-a4b-it"),
        temperature=0.7,
    )

    async with AsyncPostgresSaver.from_conn_string(
        os.environ["POSTGRES_URL"]
    ) as checkpointer:
        await checkpointer.setup()
        agent = create_agent(
            model=chat_model,
            tools=tools.get_all(),
            context_schema=tools.Context,
            middleware=[
                system_prompt,
                ToolCallLimitMiddleware(thread_limit=20, run_limit=3),
                ChatCache(get_vector_store(collection_name="chat_cache")),
                SummarizationMiddleware(
                    model=init_chat_model(
                        "google_genai:gemma-3-27b-it", temperature=0.7
                    ),
                    trigger=("tokens", 4000),
                ),
            ],
            checkpointer=checkpointer,
        )

        yield agent
