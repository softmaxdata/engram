"""Configuration management via environment variables.

v0.4: Adds IngestionConfig for canonical Reflector model configuration.
"""

from functools import lru_cache

from pydantic import BaseModel
from pydantic_settings import BaseSettings


class IngestionConfig(BaseModel):
    """Server-level configuration for the ingestion pipeline.

    CRITICAL: The Reflector model is configured HERE, not per-agent.
    This guarantees consistent bullet extraction quality regardless
    of which agent (Claude, GPT, Gemini, local model) committed
    the raw input.
    """

    # Canonical Reflector — same model processes ALL raw inputs
    reflector_model: str = "claude-haiku-4-5"
    reflector_prompt_version: str = "v1"
    max_reflection_rounds: int = 2

    # Curator configuration
    curator_dedup_threshold: float = 0.92
    curator_slow_path_model: str = "claude-haiku-4-5"

    # v0.5: Mem-α-inspired content-validity gate. When enabled, the Curator
    # runs a single batched LLM-judge call across all proposed ADD_BULLET ops
    # and drops any that fail validity (empty/trivial/malformed). One extra
    # LLM call per commit — opt-in.
    enable_validity_gate: bool = False
    validity_gate_model: str = "claude-haiku-4-5"

    # Embedding model — must be consistent within a context
    embedding_model: str = "text-embedding-3-small"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = {"env_prefix": "ENGRAM_", "env_file": ".env", "extra": "ignore"}

    host: str = "0.0.0.0"
    port: int = 5820
    log_level: str = "info"

    storage_backend: str = "sqlite"
    sqlite_path: str = "./engram.db"

    # PostgreSQL settings (used when storage_backend = "postgres")
    postgres_dsn: str = ""

    llm_model: str = "anthropic/claude-sonnet-4-20250514"
    llm_api_key: str = ""
    # Base URL for an OpenAI-compatible endpoint, a LiteLLM proxy/gateway or
    # a remote Ollama (e.g. http://gateway:4000 or http://ollama:11434).
    llm_api_base: str = ""

    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: str = ""
    embedding_api_base: str = ""

    # v0.4: Ingestion pipeline configuration
    reflector_model: str = "claude-haiku-4-5"
    reflector_prompt_version: str = "v1"
    max_reflection_rounds: int = 2
    curator_dedup_threshold: float = 0.92
    curator_slow_path_model: str = "claude-haiku-4-5"

    # v0.5: validity gate (off by default — see IngestionConfig)
    enable_validity_gate: bool = False
    validity_gate_model: str = "claude-haiku-4-5"

    # v0.6: shared API token. When set, every request except /health must send
    # "Authorization: Bearer <token>". Set this before exposing the server
    # beyond localhost (e.g. to ChatGPT or Claude.ai through a tunnel).
    api_token: str = ""

    # v0.6: run consolidation automatically after every N commits to a context
    # (0 = never; consolidation can still be triggered via the API).
    auto_consolidate_every: int = 0

    # v0.6: serve the MCP tools over streamable HTTP at /mcp (needs the [mcp]
    # extra). mcp_actor is the X-Engram-Actor used for writes made through it.
    mcp_http: bool = True
    mcp_agent_id: str = "mcp-http"
    mcp_actor: str = ""

    # v0.6: public base URL advertised in the ChatGPT Actions OpenAPI spec
    # (defaults to the URL the spec was requested from).
    public_url: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
