import os
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from langchain_milvus import Milvus


def get_vector_store(collection_name: str) -> Milvus:
    embeddings = CloudflareWorkersAIEmbeddings(
        model_name="@cf/qwen/qwen3-embedding-0.6b",
        api_token=os.getenv("CF_AI_API_TOKEN"),
        account_id=os.getenv("CF_ACCOUNT_ID"),
    )
    vector_store = Milvus(
        collection_name=collection_name,
        embedding_function=embeddings,
        auto_id=True,
        enable_dynamic_field=True,
        connection_args={
            "uri": os.environ["ZILLIZ_ENDPOINT"],
            "token": os.environ["ZILLIZ_TOKEN"],
            "db_name": os.environ["ZILLIZ_DATABASE"],
        },
    )
    return vector_store
