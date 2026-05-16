from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    api_key: str = Field(alias="openai_api_key")
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    chroma_path: str = "./chroma"
    collection_name: str = "paper_chunks"
    parent_chunk_size: int = 1000
    child_chunk_size: int = 200
    top_k: int = 5
    bm25_path: str = "./chroma/bm25.pkl"
    rrf_k: int = 60
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20
    use_bm25: bool = True
    n_papers_filter: int = 3  # top-N papers selected by summary search before chunk retrieval

    model_config = SettingsConfigDict(env_file=".env", populate_by_name=True)


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()  # type: ignore
    return _config
