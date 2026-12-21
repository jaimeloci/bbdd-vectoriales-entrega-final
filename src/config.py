import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationInfo, field_validator

load_dotenv()

# Contratos inmutables del caso Aurum Market (manifest.json y enunciado)
UUID5_NAMESPACE: uuid.UUID = uuid.UUID("34ef9344-7a3f-5eb2-b30b-aceff745758d")

ESCI_GAIN_MAP: Mapping[str, int] = {
    "E": 3,
    "S": 2,
    "C": 1,
    "I": 0,
}

# Política binaria fija para Recall@10 y MRR@10 (no variar entre experimentos)
RELEVANT_ESCI_LABELS: frozenset[str] = frozenset({"E", "S"})

DEFAULT_TOP_K: int = 10

type EmbeddingDevice = Literal["cpu", "auto", "cuda", "mps"]
_VALID_EMBEDDING_DEVICES: frozenset[str] = frozenset({"cpu", "auto", "cuda", "mps"})

DEFAULT_EMBEDDING_MODEL: str = "Snowflake/snowflake-arctic-embed-m-v2.0"
DEFAULT_EMBEDDING_BATCH_SIZE: int = 16
DEFAULT_EMBEDDING_MAX_LENGTH: int = 512


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_int(key: str, default: int | None = None) -> int | None:
    raw = os.getenv(key)
    if raw is None:
        return default
    if not raw.strip():
        return None
    return int(raw.strip())


def _env_embedding_device(default: EmbeddingDevice = "cpu") -> EmbeddingDevice:
    raw = os.getenv("EMBEDDING_DEVICE")
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value not in _VALID_EMBEDDING_DEVICES:
        raise ValueError(
            f"EMBEDDING_DEVICE inválido: {raw!r}. Valores permitidos: cpu, auto, cuda, mps."
        )
    return value  # type: ignore[return-value]


class QdrantConfig(BaseModel):
    host: str = Field(default_factory=lambda: os.getenv("QDRANT_HOST", "localhost"))
    port: int = Field(default_factory=lambda: int(os.getenv("QDRANT_PORT", "6333")))
    grpc_port: int = Field(default_factory=lambda: int(os.getenv("QDRANT_GRPC_PORT", "6334")))
    api_key: str | None = Field(default_factory=lambda: os.getenv("QDRANT_API_KEY") or None)
    timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("QDRANT_TIMEOUT_SECONDS", "30"))
    )

    collection_prefix: str = Field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_PREFIX", "aurum_market_")
    )
    collection_sample: str = Field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_SAMPLE", "aurum_market_sample")
    )
    collection_catalog: str = Field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_CATALOG", "aurum_market_catalog")
    )
    collection_events: str = Field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_EVENTS", "aurum_market_events")
    )

    hnsw_m: int = Field(default_factory=lambda: int(os.getenv("HNSW_M", "16")))
    hnsw_ef_construct: int = Field(
        default_factory=lambda: int(os.getenv("HNSW_EF_CONSTRUCT", "100"))
    )
    hnsw_full_scan_threshold: int = Field(
        default_factory=lambda: int(os.getenv("HNSW_FULL_SCAN_THRESHOLD", "1000"))
    )
    hnsw_search_ef: int = Field(default_factory=lambda: int(os.getenv("HNSW_SEARCH_EF", "64")))
    indexing_threshold_kb: int = Field(
        default_factory=lambda: int(os.getenv("INDEXING_THRESHOLD_KB", "1000"))
    )

    # Seguridad: limpieza desactivada por defecto y acotada al prefijo
    allow_destructive_cleanup: bool = Field(
        default_factory=lambda: _env_bool("ALLOW_DESTRUCTIVE_CLEANUP", False)
    )

    @field_validator("collection_sample", "collection_catalog", "collection_events")
    @classmethod
    def check_collection_prefix(cls, v: str, info: ValidationInfo) -> str:
        prefix = str(
            info.data.get("collection_prefix")
            or os.getenv("QDRANT_COLLECTION_PREFIX", "aurum_market_")
        )
        if not v.startswith(prefix):
            raise ValueError(f"{info.field_name} ('{v}') debe empezar por '{prefix}'.")
        return v


class EmbeddingConfig(BaseModel):
    model_name: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    )
    device: EmbeddingDevice = Field(default_factory=_env_embedding_device)
    batch_size: int = Field(
        default_factory=lambda: int(
            os.getenv("EMBEDDING_BATCH_SIZE", str(DEFAULT_EMBEDDING_BATCH_SIZE))
        ),
        gt=0,
    )
    max_length: int | None = Field(
        default_factory=lambda: _env_optional_int(
            "EMBEDDING_MAX_LENGTH", default=DEFAULT_EMBEDDING_MAX_LENGTH
        ),
        gt=0,
    )
    faiss_num_threads: int = Field(
        default_factory=lambda: int(os.getenv("FAISS_NUM_THREADS", "1")), gt=0
    )

    @field_validator("device", mode="before")
    @classmethod
    def normalize_device(cls, v: object) -> object:
        if isinstance(v, str):
            value = v.strip().lower()
            if value not in _VALID_EMBEDDING_DEVICES:
                raise ValueError(
                    f"EMBEDDING_DEVICE inválido: {v!r}. Valores permitidos: cpu, auto, cuda, mps."
                )
            return value
        return v


class PathsConfig(BaseModel):
    root_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = Field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    outputs_dir: Path = Field(default_factory=lambda: Path(os.getenv("OUTPUTS_DIR", "outputs")))

    def resolve_data(self, filename: str) -> Path:
        path = self.data_dir if self.data_dir.is_absolute() else self.root_dir / self.data_dir
        return path / filename

    def resolve_output(self, filename: str) -> Path:
        path = (
            self.outputs_dir
            if self.outputs_dir.is_absolute()
            else self.root_dir / self.outputs_dir
        )
        path.mkdir(parents=True, exist_ok=True)
        return path / filename


class Settings(BaseModel):
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def get_settings() -> Settings:
    return Settings()
