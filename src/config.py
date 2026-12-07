"""Typed, YAML-driven application configuration.

Precedence (highest first): constructor kwargs, environment variables
(``FDI_`` prefix, ``__`` nesting), ``.env``, ``configs/settings.yaml``,
field defaults. Secrets are only read from the environment.

Every field has a safe default so the package is importable and testable
without a config file; production runs are expected to supply
``configs/settings.yaml``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

CONFIG_ENV_VAR = "FDI_CONFIG_FILE"
DEFAULT_CONFIG_PATH = Path("configs/settings.yaml")


class YamlFileSource(PydanticBaseSettingsSource):
    """Settings source that reads a YAML mapping from ``configs/settings.yaml``."""

    def __init__(self, settings_cls: type[BaseSettings], path: Path) -> None:
        super().__init__(settings_cls)
        self._path = path

    def get_field_value(
        self, field: Any, field_name: str
    ) -> tuple[Any, str, bool]:  # pragma: no cover - required by the base class
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        if not self._path.is_file():
            return {}
        raw = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            msg = f"{self._path} must contain a YAML mapping at the top level"
            raise ValueError(msg)
        return {str(key): value for key, value in raw.items()}


# --------------------------------------------------------------------------- #
# Section models
# --------------------------------------------------------------------------- #
class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMSettings(_Section):
    provider: Literal["openai-compatible", "ollama", "none"] = "openai-compatible"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    judge_model: str | None = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1400, gt=0)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)

    @property
    def effective_judge_model(self) -> str:
        return self.judge_model or self.model


class EmbeddingSettings(_Section):
    backend: Literal["sentence_transformers", "hash"] = "hash"
    model: str = "BAAI/bge-small-en-v1.5"
    dimension: int = Field(default=384, gt=0)
    batch_size: int = Field(default=32, gt=0)
    device: str = "cpu"


class QdrantSettings(_Section):
    mode: Literal["server", "memory"] = "memory"
    url: str = "http://localhost:6333"
    api_key: SecretStr | None = None
    collection: str = "fin_doc_chunks"
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "sparse"
    distance: Literal["cosine", "dot", "euclid"] = "cosine"
    timeout_s: float = Field(default=30.0, gt=0)
    on_disk_payload: bool = True

    @property
    def collection_name(self) -> str:
        return self.collection


class ParsingSettings(_Section):
    backend: Literal["docling", "pdfplumber"] = "docling"
    do_ocr: bool = False
    do_table_structure: bool = True
    table_mode: Literal["markdown", "html"] = "markdown"
    max_pages: int | None = Field(default=None, gt=0)


class ChunkingSettings(_Section):
    parent_target_tokens: int = Field(default=900, gt=0)
    child_target_tokens: int = Field(default=280, gt=0)
    child_overlap_tokens: int = Field(default=64, ge=0)
    min_child_tokens: int = Field(default=32, ge=0)
    chars_per_token: float = Field(default=4.0, gt=0)
    respect_tables: bool = True
    semantic_boundaries: bool = False
    semantic_threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    max_parent_chars: int = Field(default=8000, gt=0)

    @field_validator("child_overlap_tokens")
    @classmethod
    def _overlap_below_child_size(cls, value: int, info: Any) -> int:
        child_size = info.data.get("child_target_tokens")
        if isinstance(child_size, int) and value >= child_size:
            msg = "chunking.child_overlap_tokens must be smaller than child_target_tokens"
            raise ValueError(msg)
        return value


class RetrievalSettings(_Section):
    hybrid: bool = True
    top_k_dense: int = Field(default=40, gt=0)
    top_k_sparse: int = Field(default=40, gt=0)
    top_k_fused: int = Field(default=24, gt=0)
    top_k_final: int = Field(default=6, gt=0)
    rrf_k: int = Field(default=60, ge=1)
    score_threshold: float | None = None
    expand_parent: bool = True
    max_chunks_per_doc: int = Field(default=6, gt=0)


class RerankerSettings(_Section):
    enabled: bool = True
    backend: Literal["flashrank", "cross_encoder", "lexical", "none"] = "lexical"
    model: str = "BAAI/bge-reranker-large"
    top_n: int = Field(default=8, gt=0)
    batch_size: int = Field(default=16, gt=0)
    device: str = "cpu"


class AgentSettings(_Section):
    max_retries: int = Field(default=2, ge=0, le=5)
    relevance_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    min_relevant_chunks: int = Field(default=1, ge=1)
    max_sub_queries: int = Field(default=4, ge=1, le=8)
    max_context_tokens: int = Field(default=6000, gt=0)
    require_citations: bool = True
    insufficient_evidence_message: str = (
        "I could not find sufficient evidence in the indexed documents to answer this "
        "question reliably. Please rephrase the question or ingest the relevant filing."
    )


class ApiSettings(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, lt=65536)
    cors_origins: list[str] = Field(default_factory=list)
    max_upload_mb: int = Field(default=40, gt=0)
    sse_heartbeat_s: float = Field(default=15.0, gt=0)
    request_timeout_s: float = Field(default=180.0, gt=0)


class EvaluationSettings(_Section):
    dataset_path: Path = Path("configs/benchmark_cases.jsonl")
    output_dir: Path = Path("artifacts/benchmarks")
    judge_enabled: bool = True
    faithfulness_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    recall_threshold: float = Field(default=0.6, ge=0.0, le=1.0)


class PathsSettings(_Section):
    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/uploads")
    artifact_dir: Path = Path("artifacts")
    bm25_stats_path: Path = Path("artifacts/bm25_stats.json")

    def ensure(self) -> None:
        """Create the mutable directories the service writes to."""
        for directory in (self.data_dir, self.upload_dir, self.artifact_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.bm25_stats_path.parent.mkdir(parents=True, exist_ok=True)


class ObservabilitySettings(_Section):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_logs: bool = False
    record_step_timings: bool = True


# --------------------------------------------------------------------------- #
# Root settings object
# --------------------------------------------------------------------------- #
class Settings(BaseSettings):
    """Root settings object; see the module docstring for precedence rules."""

    model_config = SettingsConfigDict(
        env_prefix="FDI_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "fin-doc-intel"
    environment: Literal["dev", "test", "prod"] = "dev"
    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "FDI_API_KEY"),
        description="Bearer token for the OpenAI-compatible LLM endpoint.",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    parsing: ParsingSettings = Field(default_factory=ParsingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @property
    def llm_api_key(self) -> str | None:
        return self.api_key.get_secret_value() if self.api_key is not None else None

    @property
    def llm_configured(self) -> bool:
        """True when the configured LLM endpoint can actually be called."""
        if self.llm.provider == "none":
            return False
        if self.llm.provider == "ollama":
            return True
        return self.llm_api_key is not None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        configured = os.environ.get(CONFIG_ENV_VAR)
        path = Path(configured) if configured else DEFAULT_CONFIG_PATH
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlFileSource(settings_cls, path),
            file_secret_settings,
        )


def load_settings(
    config_path: str | Path | None = None, /, **overrides: Any
) -> Settings:
    """Load settings, optionally pinning the YAML file and overriding fields.

    ``overrides`` use field names (``retrieval={"top_k_final": 10}``) and take
    precedence over both YAML and environment values.
    """
    if config_path is None:
        return Settings(**overrides)
    path = Path(config_path)
    if not path.is_file():
        msg = f"config file not found: {path}"
        raise FileNotFoundError(msg)
    previous = os.environ.get(CONFIG_ENV_VAR)
    os.environ[CONFIG_ENV_VAR] = str(path)
    try:
        return Settings(**overrides)
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV_VAR, None)
        else:
            os.environ[CONFIG_ENV_VAR] = previous


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (reads the YAML file named by the env var)."""
    return Settings()
