import os
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "anthropic")
    model: str = os.getenv("LLM_MODEL", "claude-sonnet-4-6")
    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    temperature: float = 0.3
    max_tokens: int = 4096

@dataclass
class SearchConfig:
    provider: str = os.getenv("SEARCH_PROVIDER", "tavily")
    api_key: str = os.getenv("TAVILY_API_KEY", "")
    max_results: int = 10
    include_domains: list[str] = field(default_factory=list)
    exclude_domains: list[str] = field(default_factory=list)

@dataclass
class VectorStoreConfig:
    provider: str = os.getenv("VECTOR_STORE", "chromadb")
    persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embedding_dim: int = 1536

@dataclass
class RedisConfig:
    host: str = os.getenv("REDIS_HOST", "localhost")
    port: int = int(os.getenv("REDIS_PORT", "6379"))
    db: int = int(os.getenv("REDIS_DB", "0"))
    ttl: int = 3600
    enabled: bool = os.getenv("REDIS_ENABLED", "false").lower() == "true"

@dataclass
class OutputConfig:
    formats: list[str] = field(default_factory=lambda: ["markdown", "pptx"])
    output_dir: str = os.getenv("OUTPUT_DIR", "./output")
    template_dir: str = os.getenv("TEMPLATE_DIR", "./templates")

@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    max_concurrent_tasks: int = 5
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

config = AppConfig()
