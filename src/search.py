"""Búsqueda semántica en Qdrant, prefiltrado por metadatos y fusión híbrida RRF."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from src.config import DEFAULT_TOP_K, QdrantConfig
from src.embeddings import TextEncoder, as_contiguous_float32, validate_unit_vectors
from src.lexical import BM25Retriever, LexicalSearchResult


class SearchBackendError(RuntimeError):
    """Error controlado ante fallos de comunicación o respuesta del motor vectorial."""


class SearchResult(BaseModel):
    """Resultado normalizado de búsqueda preservando la semántica del score nativo."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    rank: int = Field(ge=1)
    title: str | None = None
    brand: str | None = None
    color: str | None = None
    catalog_version: int | None = None
    active: bool | None = None
    score: float


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text if text != "" else None


def build_search_filter(
    *,
    brand_filter: str | None = None,
    active_only: bool = False,
) -> models.Filter | None:
    """Construye un filtro nativo de Qdrant para prefiltrado en HNSW."""
    conditions: list[models.Condition] = []

    if brand_filter is not None:
        conditions.append(
            models.FieldCondition(
                key="brand",
                match=models.MatchValue(value=brand_filter),
            )
        )

    if active_only:
        conditions.append(
            models.FieldCondition(
                key="active",
                match=models.MatchValue(value=True),
            )
        )

    if not conditions:
        return None
    return models.Filter(must=conditions)


def _prepare_single_query_vector(
    query_vector: np.ndarray,
    *,
    require_unit_norm: bool = True,
) -> list[float]:
    arr = np.asarray(query_vector, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    q_mat = as_contiguous_float32(arr)
    if q_mat.shape[0] != 1:
        raise ValueError(
            f"Se esperaba un único vector de consulta, pero se recibieron {q_mat.shape[0]}."
        )
    if require_unit_norm and not validate_unit_vectors(q_mat):
        raise ValueError("El vector de consulta debe cumplir norma L2 = 1.0.")
    return q_mat[0].tolist()


def _scored_point_to_result(point: Any, rank: int) -> SearchResult:
    payload: Mapping[str, Any] = point.payload or {}
    raw_version = payload.get("catalog_version")
    raw_active = payload.get("active")
    return SearchResult(
        product_id=str(payload.get("product_id", point.id)),
        rank=rank,
        title=_optional_str(payload.get("title")),
        brand=_optional_str(payload.get("brand")),
        color=_optional_str(payload.get("color")),
        catalog_version=int(raw_version) if raw_version is not None else None,
        active=bool(raw_active) if raw_active is not None else None,
        score=float(point.score),
    )


class QdrantSearcher:
    """Buscador semántico sobre Qdrant con prefiltrado obligatorio y control de HNSW."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        config: QdrantConfig,
        *,
        encoder: TextEncoder | None = None,
        require_unit_norm: bool = True,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._config = config
        self._encoder = encoder
        self._require_unit_norm = require_unit_norm

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def search_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        brand_filter: str | None = None,
        active_only: bool = False,
        hnsw_ef: int | None = None,
    ) -> list[SearchResult]:
        """Ejecuta búsqueda vectorial con prefiltrado nativo y score coseno de Qdrant."""
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que 0.")

        effective_ef = hnsw_ef if hnsw_ef is not None else self._config.hnsw_search_ef
        if effective_ef <= 0:
            raise ValueError("hnsw_ef debe ser mayor que 0.")

        q_vec = _prepare_single_query_vector(
            query_vector, require_unit_norm=self._require_unit_norm
        )
        query_filter = build_search_filter(
            brand_filter=brand_filter,
            active_only=active_only,
        )

        try:
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=q_vec,
                query_filter=query_filter,
                search_params=models.SearchParams(hnsw_ef=effective_ef),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise SearchBackendError(
                f"Error consultando la colección {self._collection_name!r} en Qdrant: {exc}"
            ) from exc

        points = getattr(response, "points", None) or []
        return [
            _scored_point_to_result(point, rank=rank)
            for rank, point in enumerate(points, start=1)
        ]

    def search_text(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        brand_filter: str | None = None,
        active_only: bool = False,
        hnsw_ef: int | None = None,
    ) -> list[SearchResult]:
        """Codifica una consulta textual y ejecuta búsqueda semántica en Qdrant."""
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que 0.")
        if not query or not query.strip():
            return []
        if self._encoder is None:
            raise ValueError(
                "Se requiere un TextEncoder configurado en QdrantSearcher para search_text."
            )

        q_vec = self._encoder.encode_queries([query])[0]
        return self.search_vector(
            q_vec,
            top_k=top_k,
            brand_filter=brand_filter,
            active_only=active_only,
            hnsw_ef=hnsw_ef,
        )

    def search_batch_vectors(
        self,
        queries_df: pd.DataFrame,
        query_vectors: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        id_column: str = "query_id",
        brand_filter_col: str | None = None,
        active_only: bool = False,
        hnsw_ef: int | None = None,
    ) -> dict[str, list[SearchResult]]:
        """Ejecuta búsqueda por lotes a partir de vectores precalculados."""
        if id_column not in queries_df.columns:
            raise ValueError(f"Columna {id_column!r} ausente en queries_df.")

        q_mat = as_contiguous_float32(query_vectors)
        if len(queries_df) != q_mat.shape[0]:
            raise ValueError(
                f"queries_df ({len(queries_df)}) y query_vectors ({q_mat.shape[0]}) no coinciden."
            )

        results: dict[str, list[SearchResult]] = {}
        for idx, (_, row) in enumerate(queries_df.iterrows()):
            qid = str(row[id_column])
            brand_val = (
                _optional_str(row[brand_filter_col])
                if brand_filter_col is not None and brand_filter_col in queries_df.columns
                else None
            )
            results[qid] = self.search_vector(
                q_mat[idx],
                top_k=top_k,
                brand_filter=brand_val,
                active_only=active_only,
                hnsw_ef=hnsw_ef,
            )
        return results


def rankings_from_results(
    results_by_query: Mapping[str, Sequence[SearchResult]],
) -> dict[str, list[str]]:
    """Extrae {query_id: [product_id, ...]} listo para evaluate_rankings."""
    return {
        qid: [hit.product_id for hit in hits]
        for qid, hits in results_by_query.items()
    }


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchResult | LexicalSearchResult]],
    *,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[SearchResult]:
    """Fusiona múltiples rankings mediante Reciprocal Rank Fusion (RRF) determinista."""
    if top_k <= 0:
        raise ValueError("top_k debe ser mayor que 0.")
    if rrf_k <= 0:
        raise ValueError("rrf_k debe ser mayor que 0.")
    if not ranked_lists:
        return []

    if weights is not None:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights debe tener la misma longitud que ranked_lists.")
        effective_weights = [float(w) for w in weights]
    else:
        effective_weights = [1.0] * len(ranked_lists)

    rrf_scores: dict[str, float] = {}
    first_seen_order: dict[str, int] = {}
    metadata_by_id: dict[str, SearchResult | LexicalSearchResult] = {}

    order_counter = 0
    for weight, hits in zip(effective_weights, ranked_lists, strict=True):
        for position, hit in enumerate(hits, start=1):
            pid = hit.product_id
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + weight / (rrf_k + position)
            if pid not in first_seen_order:
                first_seen_order[pid] = order_counter
                order_counter += 1
            if pid not in metadata_by_id or isinstance(hit, SearchResult):
                metadata_by_id[pid] = hit

    ordered_ids = sorted(
        rrf_scores.keys(),
        key=lambda pid: (-rrf_scores[pid], first_seen_order[pid]),
    )[:top_k]

    fused: list[SearchResult] = []
    for rank, pid in enumerate(ordered_ids, start=1):
        meta = metadata_by_id[pid]
        fused.append(
            SearchResult(
                product_id=pid,
                rank=rank,
                title=meta.title,
                brand=meta.brand,
                color=meta.color,
                catalog_version=(
                    meta.catalog_version if isinstance(meta, SearchResult) else None
                ),
                active=meta.active if isinstance(meta, SearchResult) else None,
                score=float(rrf_scores[pid]),
            )
        )
    return fused


def hybrid_search_rrf(
    query: str,
    query_vector: np.ndarray,
    *,
    qdrant_searcher: QdrantSearcher,
    bm25_retriever: BM25Retriever,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = 50,
    brand_filter: str | None = None,
    active_only: bool = False,
    hnsw_ef: int | None = None,
    rrf_k: int = 60,
    weights: tuple[float, float] = (1.0, 1.0),
) -> list[SearchResult]:
    """Combina búsqueda densa en Qdrant y léxica BM25 mediante RRF respetando el filtro."""
    if top_k <= 0:
        raise ValueError("top_k debe ser mayor que 0.")
    if candidate_k < top_k:
        raise ValueError("candidate_k debe ser mayor o igual que top_k.")
    if not query or not query.strip():
        return []

    dense_hits = qdrant_searcher.search_vector(
        query_vector,
        top_k=candidate_k,
        brand_filter=brand_filter,
        active_only=active_only,
        hnsw_ef=hnsw_ef,
    )
    lexical_hits = bm25_retriever.search(
        query,
        top_k=candidate_k,
        brand_filter=brand_filter,
    )
    return reciprocal_rank_fusion(
        [dense_hits, lexical_hits],
        top_k=top_k,
        rrf_k=rrf_k,
        weights=weights,
    )
