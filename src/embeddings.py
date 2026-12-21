"""Codificación vectorial por lotes y contratos de modelos de embeddings."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import EmbeddingDevice
from src.preprocessing import TextStrategy, build_document_text

type EncodingRole = Literal["query", "document", "duplicate"]

_ECOMMERCE_QUERY_INSTRUCTION = (
    "Instruct: Given an e-commerce search query in Spanish, "
    "retrieve relevant product listings\nQuery: "
)


class EmbeddingModelContract(BaseModel):
    """Contrato operativo de un modelo de embeddings para búsqueda y duplicados."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(min_length=1)
    query_prefix: str = ""
    document_prefix: str = ""
    duplicate_prefix: str = ""
    recommended_max_length: int = Field(default=512, gt=0)
    native_max_length: int = Field(default=512, gt=0)
    embedding_dim: int | None = Field(default=None, gt=0)
    supports_mrl: bool = False
    normalize_embeddings: bool = True
    notes: str = ""

    @model_validator(mode="after")
    def _validate_max_lengths(self) -> "EmbeddingModelContract":
        if self.recommended_max_length > self.native_max_length:
            raise ValueError(
                "recommended_max_length no puede superar native_max_length."
            )
        return self

    def format_query(self, query: str) -> str:
        """Formatea una consulta de descubrimiento semántico según el contrato."""
        cleaned = query.strip()
        return f"{self.query_prefix}{cleaned}"

    def format_document(self, text: str, title: str | None = None) -> str:
        """Formatea una ficha de catálogo para indexación vectorial."""
        return _apply_document_prefix(self.document_prefix, text, title=title)

    def format_duplicate(self, text: str, title: str | None = None) -> str:
        """Formatea una ficha entrante para consulta simétrica de duplicados."""
        return _apply_document_prefix(self.duplicate_prefix, text, title=title)


def _apply_document_prefix(
    prefix: str, text: str, *, title: str | None = None
) -> str:
    cleaned_text = text.strip()
    if "{title}" in prefix:
        safe_title = title.strip() if title and title.strip() else "none"
        rendered_prefix = prefix.replace("{title}", safe_title)
        return f"{rendered_prefix}{cleaned_text}"
    return f"{prefix}{cleaned_text}"


KNOWN_MODEL_CONTRACTS: Mapping[str, EmbeddingModelContract] = {
    "intfloat/multilingual-e5-small": EmbeddingModelContract(
        model_name="intfloat/multilingual-e5-small",
        query_prefix="query: ",
        document_prefix="passage: ",
        duplicate_prefix="passage: ",
        recommended_max_length=512,
        native_max_length=512,
        embedding_dim=384,
        supports_mrl=False,
        notes="Baseline denso rápido en CPU (referencia de clase; límite nativo de 512 tokens).",
    ),
    "intfloat/multilingual-e5-base": EmbeddingModelContract(
        model_name="intfloat/multilingual-e5-base",
        query_prefix="query: ",
        document_prefix="passage: ",
        duplicate_prefix="passage: ",
        recommended_max_length=512,
        native_max_length=512,
        embedding_dim=768,
        supports_mrl=False,
        notes="Control intermedio de la familia multilingual-e5 a 768 dimensiones.",
    ),
    "Snowflake/snowflake-arctic-embed-m-v2.0": EmbeddingModelContract(
        model_name="Snowflake/snowflake-arctic-embed-m-v2.0",
        query_prefix="query: ",
        document_prefix="",
        duplicate_prefix="",
        recommended_max_length=512,
        native_max_length=8192,
        embedding_dim=768,
        supports_mrl=True,
        notes=(
            "Modelo seleccionado: prefijo solo en consultas, "
            "documentos sin prefijo y corte óptimo en 512 tokens."
        ),
    ),
}


def get_model_contract(
    model_name: str,
    *,
    fallback_max_length: int = 512,
) -> EmbeddingModelContract:
    """Devuelve el contrato registrado para el modelo o un contrato neutro seguro."""
    if model_name in KNOWN_MODEL_CONTRACTS:
        return KNOWN_MODEL_CONTRACTS[model_name]
    return EmbeddingModelContract(
        model_name=model_name,
        query_prefix="",
        document_prefix="",
        duplicate_prefix="",
        recommended_max_length=fallback_max_length,
        native_max_length=fallback_max_length,
        embedding_dim=None,
        supports_mrl=False,
        notes="Contrato neutro por defecto para modelo no registrado.",
    )


def as_contiguous_float32(vectors: np.ndarray) -> np.ndarray:
    """Valida una matriz 2D finita y la devuelve contigua en CPU con dtype float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"Se esperaba una matriz 2D de embeddings, pero se recibió ndim={arr.ndim}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("La matriz de embeddings contiene valores NaN o infinitos.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def l2_normalize(
    vectors: np.ndarray,
    *,
    truncate_dim: int | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Aplica truncado MRL opcional y normalización L2 estricta (norma = 1.0)."""
    arr = as_contiguous_float32(vectors)
    if truncate_dim is not None:
        if truncate_dim <= 0 or truncate_dim > arr.shape[1]:
            raise ValueError(
                f"truncate_dim={truncate_dim} fuera de rango para dimensión {arr.shape[1]}."
            )
        arr = np.ascontiguousarray(arr[:, :truncate_dim], dtype=np.float32)

    if arr.shape[0] == 0:
        return arr

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= eps):
        raise ValueError(
            "No se puede normalizar L2 un vector de norma cero o casi cero."
        )
    normalized = arr / norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


def validate_unit_vectors(vectors: np.ndarray, *, atol: float = 1e-4) -> bool:
    """Comprueba que la matriz es 2D, float32, contigua, finita y con norma L2 = 1.0."""
    if not isinstance(vectors, np.ndarray):
        return False
    if vectors.ndim != 2 or vectors.dtype != np.float32 or not vectors.flags["C_CONTIGUOUS"]:
        return False
    if not np.all(np.isfinite(vectors)):
        return False
    if vectors.shape[0] == 0:
        return True
    norms = np.linalg.norm(vectors, axis=1)
    return bool(np.allclose(norms, 1.0, atol=atol))


class _SentenceTransformerLike(Protocol):
    """Subconjunto mínimo del API de SentenceTransformer usado por el encoder."""

    max_seq_length: int

    def get_sentence_embedding_dimension(self) -> int | None: ...

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> np.ndarray: ...


class TextEncoder(Protocol):
    """Interfaz común de codificación vectorial desacoplada del backend concreto."""

    @property
    def model_name(self) -> str: ...

    @property
    def contract(self) -> EmbeddingModelContract: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def effective_max_length(self) -> int: ...

    def encode_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray: ...

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray: ...

    def encode_duplicates(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray: ...

    def metadata(self) -> dict[str, object]: ...


class SentenceTransformerEncoder:
    """Encoder local sobre sentence-transformers con contrato explícito y L2 estricto."""

    def __init__(
        self,
        model_name: str,
        *,
        device: EmbeddingDevice = "cpu",
        batch_size: int = 64,
        max_length: int | None = None,
        truncate_dim: int | None = None,
        contract: EmbeddingModelContract | None = None,
        show_progress_bar: bool = False,
        trust_remote_code: bool = False,
        model: _SentenceTransformerLike | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que 0.")
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length debe ser mayor que 0.")
        if truncate_dim is not None and truncate_dim <= 0:
            raise ValueError("truncate_dim debe ser mayor que 0.")

        self._contract = contract or get_model_contract(model_name)
        if truncate_dim is not None and not self._contract.supports_mrl:
            raise ValueError(
                f"El modelo {self._contract.model_name!r} no declara soporte MRL "
                f"para truncate_dim={truncate_dim}."
            )

        self._device: EmbeddingDevice = device
        self._batch_size = batch_size
        self._truncate_dim = truncate_dim
        self._show_progress_bar = show_progress_bar
        self._trust_remote_code = trust_remote_code
        self._effective_max_length = (
            min(max_length, self._contract.native_max_length)
            if max_length is not None
            else self._contract.recommended_max_length
        )
        self._model: _SentenceTransformerLike | None = model
        if self._model is not None:
            self._configure_loaded_model(self._model)

    def _configure_loaded_model(self, model: _SentenceTransformerLike) -> None:
        model.max_seq_length = self._effective_max_length

    def _ensure_model(self) -> _SentenceTransformerLike:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            resolved_device: str | None = None if self._device == "auto" else self._device
            loaded = SentenceTransformer(
                self._contract.model_name,
                device=resolved_device,
                trust_remote_code=self._trust_remote_code,
            )
            self._configure_loaded_model(loaded)
            self._model = loaded
        return self._model

    @property
    def model_name(self) -> str:
        return self._contract.model_name

    @property
    def contract(self) -> EmbeddingModelContract:
        return self._contract

    @property
    def device(self) -> EmbeddingDevice:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def effective_max_length(self) -> int:
        return self._effective_max_length

    @property
    def truncate_dim(self) -> int | None:
        return self._truncate_dim

    @property
    def embedding_dim(self) -> int:
        if self._truncate_dim is not None:
            return self._truncate_dim
        if self._model is not None:
            native_dim = self._model.get_sentence_embedding_dimension()
            if native_dim is not None:
                return int(native_dim)
        if self._contract.embedding_dim is not None:
            return self._contract.embedding_dim
        model = self._ensure_model()
        native_dim = model.get_sentence_embedding_dimension()
        if native_dim is None:
            raise RuntimeError(
                f"No se pudo determinar la dimensión del modelo {self.model_name!r}."
            )
        return int(native_dim)

    def _encode_formatted(
        self,
        formatted_texts: list[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        effective_batch_size = batch_size or self._batch_size
        if effective_batch_size <= 0:
            raise ValueError("batch_size debe ser mayor que 0.")

        if not formatted_texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        model = self._ensure_model()
        raw = model.encode(
            formatted_texts,
            batch_size=effective_batch_size,
            show_progress_bar=self._show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        raw_matrix = as_contiguous_float32(raw)
        if self._contract.normalize_embeddings:
            return l2_normalize(raw_matrix, truncate_dim=self._truncate_dim)
        if self._truncate_dim is not None:
            if self._truncate_dim > raw_matrix.shape[1]:
                raise ValueError(
                    f"truncate_dim={self._truncate_dim} excede la dimensión {raw_matrix.shape[1]}."
                )
            return np.ascontiguousarray(
                raw_matrix[:, : self._truncate_dim], dtype=np.float32
            )
        return raw_matrix

    def encode_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Codifica consultas aplicando el prefijo o instrucción de recuperación."""
        formatted = [self._contract.format_query(query) for query in queries]
        return self._encode_formatted(formatted, batch_size=batch_size)

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Codifica fichas de catálogo respetando el prefijo de documento del modelo."""
        if titles is not None and len(titles) != len(texts):
            raise ValueError(
                f"titles ({len(titles)}) y texts ({len(texts)}) deben tener igual longitud."
            )
        title_iter = titles if titles is not None else [None] * len(texts)
        formatted = [
            self._contract.format_document(text, title=title)
            for text, title in zip(texts, title_iter, strict=True)
        ]
        return self._encode_formatted(formatted, batch_size=batch_size)

    def encode_duplicates(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Codifica fichas entrantes para comparación simétrica contra el catálogo."""
        if titles is not None and len(titles) != len(texts):
            raise ValueError(
                f"titles ({len(titles)}) y texts ({len(texts)}) deben tener igual longitud."
            )
        title_iter = titles if titles is not None else [None] * len(texts)
        formatted = [
            self._contract.format_duplicate(text, title=title)
            for text, title in zip(texts, title_iter, strict=True)
        ]
        return self._encode_formatted(formatted, batch_size=batch_size)

    def metadata(self) -> dict[str, object]:
        """Devuelve un resumen serializable del contrato y parámetros de inferencia."""
        return {
            "model_name": self.model_name,
            "device": self._device,
            "batch_size": self._batch_size,
            "effective_max_length": self._effective_max_length,
            "native_max_length": self._contract.native_max_length,
            "embedding_dim": self.embedding_dim,
            "truncate_dim": self._truncate_dim,
            "normalize_embeddings": self._contract.normalize_embeddings,
            "query_prefix": self._contract.query_prefix,
            "document_prefix": self._contract.document_prefix,
            "duplicate_prefix": self._contract.duplicate_prefix,
        }


def encode_catalog_dataframe(
    encoder: TextEncoder,
    catalog_df: pd.DataFrame,
    *,
    strategy: TextStrategy = "clean_html",
    batch_size: int | None = None,
) -> np.ndarray:
    """Construye los textos según estrategia y codifica un DataFrame de catálogo."""
    texts = [
        build_document_text(row, strategy=strategy)
        for _, row in catalog_df.iterrows()
    ]
    titles = (
        [None if pd.isna(v) else str(v) for v in catalog_df["title"].tolist()]
        if "title" in catalog_df.columns
        else None
    )
    return encoder.encode_documents(texts, titles=titles, batch_size=batch_size)


def _hash_product_ids(product_ids: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    for pid in product_ids:
        hasher.update(pid.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def save_embedding_matrix(
    vectors: np.ndarray,
    product_ids: Sequence[str],
    output_prefix: Path,
    *,
    metadata: Mapping[str, object] | None = None,
) -> tuple[Path, Path]:
    """Guarda matriz float32 contigua (.npy) junto con metadatos verificables (.json)."""
    matrix = as_contiguous_float32(vectors)
    if matrix.shape[0] != len(product_ids):
        raise ValueError(
            f"Número de vectores ({matrix.shape[0]}) distinto al de "
            f"product_ids ({len(product_ids)})."
        )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    npy_path = output_prefix.with_suffix(".npy")
    meta_path = output_prefix.with_suffix(".meta.json")

    np.save(npy_path, matrix)
    payload: dict[str, object] = {
        "num_vectors": int(matrix.shape[0]),
        "embedding_dim": int(matrix.shape[1]),
        "dtype": str(matrix.dtype),
        "unit_normalized": validate_unit_vectors(matrix),
        "product_ids_sha256": _hash_product_ids(product_ids),
        "extra": dict(metadata) if metadata is not None else {},
    }
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return npy_path, meta_path


def load_embedding_matrix(
    output_prefix: Path,
    *,
    expected_product_ids: Sequence[str] | None = None,
    require_unit_norm: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Carga una matriz guardada verificando alineación de product_ids y normalización."""
    npy_path = output_prefix.with_suffix(".npy")
    meta_path = output_prefix.with_suffix(".meta.json")

    matrix = as_contiguous_float32(np.load(npy_path))
    meta: dict[str, object] = json.loads(meta_path.read_text(encoding="utf-8"))

    if expected_product_ids is not None:
        expected_hash = _hash_product_ids(expected_product_ids)
        if meta.get("product_ids_sha256") != expected_hash:
            raise ValueError(
                "Los product_ids del catálogo no coinciden con la matriz de embeddings cargada."
            )
    if require_unit_norm and not validate_unit_vectors(matrix):
        raise ValueError("La matriz cargada no cumple el contrato de norma L2 = 1.0.")

    return matrix, meta
