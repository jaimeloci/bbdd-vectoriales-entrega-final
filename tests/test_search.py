"""Tests unitarios y de integración para búsqueda en Qdrant, prefiltrado y fusión RRF."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qdrant_client import models

from src.config import QdrantConfig, Settings, get_settings
from src.embeddings import l2_normalize
from src.lexical import LexicalSearchResult
from src.preprocessing import load_csv_safe
from src.qdrant_store import create_qdrant_client, get_collection_health
from src.search import (
    QdrantSearcher,
    SearchBackendError,
    SearchResult,
    build_search_filter,
    rankings_from_results,
    reciprocal_rank_fusion,
)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


class _FakeQueryClient:
    """Doble de prueba para inspeccionar filtros, SearchParams y errores en query_points."""

    def __init__(
        self,
        points: list[Any] | None = None,
        *,
        raise_error: Exception | None = None,
    ) -> None:
        self.points = points or []
        self.raise_error = raise_error
        self.last_kwargs: dict[str, Any] = {}

    def query_points(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        if self.raise_error is not None:
            raise self.raise_error
        return SimpleNamespace(points=self.points)


# --- 1. Pruebas unitarias (sin dependencia de Docker) ---


def test_build_search_filter_combinations() -> None:
    assert build_search_filter() is None

    only_brand = build_search_filter(brand_filter="NIKE")
    assert only_brand is not None
    assert only_brand.must is not None
    assert len(only_brand.must) == 1
    assert only_brand.must[0] == models.FieldCondition(
        key="brand",
        match=models.MatchValue(value="NIKE"),
    )

    both = build_search_filter(brand_filter="NAN", active_only=True)
    assert both is not None
    assert both.must is not None
    assert len(both.must) == 2


def test_qdrant_searcher_passes_prefilter_and_hnsw_ef() -> None:
    cfg = QdrantConfig(hnsw_search_ef=64)
    fake_points = [
        SimpleNamespace(
            id="uuid-1",
            score=0.9123,
            payload={
                "product_id": "P001",
                "title": "Zapatillas Running",
                "brand": "NIKE",
                "color": "Negro",
                "catalog_version": 1,
                "active": True,
            },
        ),
        SimpleNamespace(
            id="uuid-2",
            score=0.8456,
            payload={
                "product_id": "P002",
                "title": "Camiseta Técnica",
                "brand": "NIKE",
                "color": None,
                "catalog_version": 1,
                "active": True,
            },
        ),
    ]
    fake_client = _FakeQueryClient(points=fake_points)
    searcher = QdrantSearcher(
        client=fake_client,  # type: ignore[arg-type]
        collection_name=cfg.collection_catalog,
        config=cfg,
    )

    q_vec = l2_normalize(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))[0]
    results = searcher.search_vector(
        q_vec,
        top_k=5,
        brand_filter="NIKE",
        active_only=True,
        hnsw_ef=128,
    )

    assert len(results) == 2
    assert results[0].product_id == "P001"
    assert results[0].rank == 1
    assert results[0].brand == "NIKE"
    assert results[0].score == pytest.approx(0.9123)
    assert results[1].rank == 2
    assert results[1].color is None

    assert fake_client.last_kwargs["collection_name"] == cfg.collection_catalog
    assert fake_client.last_kwargs["limit"] == 5
    assert fake_client.last_kwargs["search_params"] == models.SearchParams(hnsw_ef=128)
    assert fake_client.last_kwargs["query_filter"] is not None
    assert fake_client.last_kwargs["with_payload"] is True
    assert fake_client.last_kwargs["with_vectors"] is False


def test_qdrant_searcher_handles_empty_queries_and_backend_errors() -> None:
    cfg = QdrantConfig()
    fake_empty = _FakeQueryClient(points=[])
    searcher = QdrantSearcher(
        client=fake_empty,  # type: ignore[arg-type]
        collection_name=cfg.collection_catalog,
        config=cfg,
    )

    assert searcher.search_text("   ", top_k=10) == []

    q_vec = l2_normalize(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))[0]
    assert searcher.search_vector(q_vec, top_k=10, brand_filter="MARCA_INEXISTENTE") == []

    fake_down = _FakeQueryClient(raise_error=ConnectionError("Qdrant caído"))
    searcher_down = QdrantSearcher(
        client=fake_down,  # type: ignore[arg-type]
        collection_name=cfg.collection_catalog,
        config=cfg,
    )
    with pytest.raises(SearchBackendError, match="Error consultando"):
        searcher_down.search_vector(q_vec, top_k=5)


def test_reciprocal_rank_fusion_combines_dense_and_lexical_deterministically() -> None:
    dense = [
        SearchResult(product_id="A", rank=1, title="Prod A", brand="X", score=0.90),
        SearchResult(product_id="B", rank=2, title="Prod B", brand="X", score=0.80),
    ]
    lexical = [
        LexicalSearchResult(product_id="B", rank=1, title="Prod B", brand="X", score=12.4),
        LexicalSearchResult(product_id="C", rank=2, title="Prod C", brand="X", score=9.1),
    ]

    fused = reciprocal_rank_fusion([dense, lexical], top_k=3, rrf_k=60)
    assert [hit.product_id for hit in fused] == ["B", "A", "C"]
    assert [hit.rank for hit in fused] == [1, 2, 3]
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert rankings_from_results({"q1": fused}) == {"q1": ["B", "A", "C"]}


# --- 2. Pruebas de integración contra aurum_market_catalog en Docker ---


def _require_populated_catalog(settings: Settings):
    client = create_qdrant_client(settings.qdrant)
    try:
        if not client.collection_exists(settings.qdrant.collection_catalog):
            client.close()
            pytest.skip(
                f"Colección {settings.qdrant.collection_catalog!r} no disponible en Qdrant."
            )
        health = get_collection_health(client, settings.qdrant.collection_catalog)
        if health.points_count != 15000:
            client.close()
            pytest.skip(
                f"Colección {settings.qdrant.collection_catalog!r} tiene "
                f"{health.points_count} puntos (se esperaban 15000)."
            )
    except Exception as exc:  # pragma: no cover - entorno sin Docker activo
        client.close()
        pytest.skip(f"Qdrant local no disponible: {exc}")
    return client


def test_qdrant_live_brand_prefilter_zero_leaks_and_empty_brand(settings: Settings) -> None:
    filtered_path: Path = settings.paths.resolve_data("consultas_filtradas.csv")
    if not filtered_path.exists():
        pytest.skip(f"Fichero no encontrado en {filtered_path}")

    client = _require_populated_catalog(settings)
    try:
        searcher = QdrantSearcher(
            client=client,
            collection_name=settings.qdrant.collection_catalog,
            config=settings.qdrant,
        )
        filtered_df = load_csv_safe(filtered_path)
        rng = np.random.default_rng(7)
        probe_vec = l2_normalize(rng.standard_normal((1, 768)).astype(np.float32))[0]

        for _, row in filtered_df.iterrows():
            expected_brand = str(row["filter_value"])
            hits = searcher.search_vector(
                probe_vec,
                top_k=10,
                brand_filter=expected_brand,
                active_only=True,
            )
            assert len(hits) == 10
            assert len({hit.product_id for hit in hits}) == 10
            assert all(hit.brand == expected_brand for hit in hits), (
                f"Fuga de marca detectada para {expected_brand!r}"
            )

        # Marca inexistente: debe devolver lista vacía sin lanzar excepción
        empty_hits = searcher.search_vector(
            probe_vec,
            top_k=10,
            brand_filter="MARCA_QUE_NO_EXISTE_AURUM_999",
        )
        assert empty_hits == []
    finally:
        client.close()
