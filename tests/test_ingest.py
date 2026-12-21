"""Tests unitarios y de integración para esquema, guardrails e ingesta idempotente en Qdrant."""

import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qdrant_client import models

from src.config import QdrantConfig, Settings, get_settings
from src.embeddings import l2_normalize
from src.preprocessing import compute_record_id, load_catalog
from src.qdrant_store import (
    PAYLOAD_FIELDS,
    build_point_payload,
    create_qdrant_client,
    delete_collection_safe,
    ensure_collection,
    ingest_catalog,
)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


class _FakeQdrantClient:
    """Doble de prueba para verificar el orden exacto de llamadas en el plano de control."""

    def __init__(self, *, exists: bool = False) -> None:
        self.exists = exists
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def collection_exists(self, collection_name: str) -> bool:
        self.calls.append(("collection_exists", {"collection_name": collection_name}))
        return self.exists

    def create_collection(self, **kwargs: Any) -> bool:
        self.calls.append(("create_collection", kwargs))
        self.exists = True
        return True

    def create_payload_index(self, **kwargs: Any) -> None:
        self.calls.append(("create_payload_index", kwargs))

    def delete_collection(self, collection_name: str) -> bool:
        self.calls.append(("delete_collection", {"collection_name": collection_name}))
        self.exists = False
        return True


def _make_mini_catalog() -> pd.DataFrame:
    rows = [
        {
            "record_id": compute_record_id("B088HPZYZ8"),
            "product_id": "B088HPZYZ8",
            "title": "Nan ExpertPRO sin lactosa",
            "brand": "NAN",
            "color": None,
            "locale": "es",
            "text": "<p>Fórmula infantil sin lactosa</p>",
            "catalog_version": 1,
            "active": True,
        },
        {
            "record_id": compute_record_id("B0818K237B"),
            "product_id": "B0818K237B",
            "title": "Producto de prueba",
            "brand": None,
            "color": "Negro",
            "locale": "es",
            "text": "Descripción larga que no debe guardarse en payload",
            "catalog_version": 1,
            "active": True,
        },
    ]
    return pd.DataFrame(rows)


# --- 1. Pruebas unitarias (sin dependencia de Docker) ---


def test_build_point_payload_excludes_text_and_preserves_nan_brand() -> None:
    df = _make_mini_catalog()
    payload_nan = build_point_payload(df.iloc[0])
    payload_null = build_point_payload(df.iloc[1])

    assert set(payload_nan.keys()) == set(PAYLOAD_FIELDS)
    assert "text" not in payload_nan
    assert "record_id" not in payload_nan
    assert payload_nan["brand"] == "NAN"
    assert payload_nan["color"] is None
    assert payload_nan["catalog_version"] == 1
    assert payload_nan["active"] is True

    assert payload_null["brand"] is None
    assert payload_null["color"] == "Negro"


def test_ensure_collection_creates_payload_indexes_after_collection_with_hnsw_params() -> None:
    cfg = QdrantConfig(
        hnsw_m=16,
        hnsw_ef_construct=100,
        hnsw_full_scan_threshold=1000,
        indexing_threshold_kb=1000,
    )
    fake = _FakeQdrantClient(exists=False)

    created = ensure_collection(
        client=fake,  # type: ignore[arg-type]
        collection_name=cfg.collection_catalog,
        vector_size=768,
        config=cfg,
    )
    assert created is True

    op_names = [name for name, _ in fake.calls]
    assert op_names == [
        "collection_exists",
        "create_collection",
        "create_payload_index",
        "create_payload_index",
    ]

    create_kwargs = fake.calls[1][1]
    assert create_kwargs["vectors_config"] == models.VectorParams(
        size=768,
        distance=models.Distance.COSINE,
    )
    assert create_kwargs["hnsw_config"] == models.HnswConfigDiff(
        m=16,
        ef_construct=100,
        full_scan_threshold=1000,
    )
    assert create_kwargs["optimizers_config"] == models.OptimizersConfigDiff(
        indexing_threshold=1000,
    )

    idx_brand = fake.calls[2][1]
    idx_active = fake.calls[3][1]
    assert idx_brand["field_name"] == "brand"
    assert idx_brand["field_schema"] == models.PayloadSchemaType.KEYWORD
    assert idx_brand["wait"] is True
    assert idx_active["field_name"] == "active"
    assert idx_active["field_schema"] == models.PayloadSchemaType.BOOL
    assert idx_active["wait"] is True


def test_delete_collection_safe_enforces_guardrail_and_prefix() -> None:
    fake = _FakeQdrantClient(exists=True)

    cfg_locked = QdrantConfig(allow_destructive_cleanup=False)
    with pytest.raises(PermissionError, match="ALLOW_DESTRUCTIVE_CLEANUP=false"):
        delete_collection_safe(
            client=fake,  # type: ignore[arg-type]
            collection_name=cfg_locked.collection_sample,
            config=cfg_locked,
        )

    cfg_unlocked = QdrantConfig(allow_destructive_cleanup=True)
    with pytest.raises(ValueError, match="debe empezar por"):
        delete_collection_safe(
            client=fake,  # type: ignore[arg-type]
            collection_name="coleccion_ajena",
            config=cfg_unlocked,
        )

    deleted = delete_collection_safe(
        client=fake,  # type: ignore[arg-type]
        collection_name=cfg_unlocked.collection_sample,
        config=cfg_unlocked,
    )
    assert deleted is True


def test_ingest_catalog_rejects_misaligned_or_unnormalized_vectors() -> None:
    cfg = QdrantConfig()
    fake = _FakeQdrantClient(exists=True)
    df = _make_mini_catalog()

    wrong_rows = l2_normalize(np.ones((1, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="Desalineación"):
        ingest_catalog(
            client=fake,  # type: ignore[arg-type]
            collection_name=cfg.collection_sample,
            catalog_df=df,
            vectors=wrong_rows,
            config=cfg,
        )

    unnormalized = np.full((2, 8), 3.0, dtype=np.float32)
    with pytest.raises(ValueError, match="norma L2 = 1.0"):
        ingest_catalog(
            client=fake,  # type: ignore[arg-type]
            collection_name=cfg.collection_sample,
            catalog_df=df,
            vectors=unnormalized,
            config=cfg,
        )


# --- 2. Pruebas de integración contra Qdrant local en Docker ---


def _require_live_qdrant(settings: Settings):
    client = create_qdrant_client(settings.qdrant)
    try:
        client.get_collections()
    except Exception as exc:  # pragma: no cover - entorno sin Docker activo
        client.close()
        pytest.skip(
            f"Qdrant local no disponible en "
            f"{settings.qdrant.host}:{settings.qdrant.port}: {exc}"
        )
    return client


def test_qdrant_live_idempotent_ingest_hnsw_and_nan_brand(settings: Settings) -> None:
    sample_path: Path = settings.paths.resolve_data("catalogo_muestra.csv")
    if not sample_path.exists():
        pytest.skip(f"Fichero no encontrado en {sample_path}")

    client = _require_live_qdrant(settings)
    temp_collection = f"{settings.qdrant.collection_prefix}test_ingest_{uuid.uuid4().hex[:8]}"
    test_cfg = settings.qdrant.model_copy(
        update={
            "indexing_threshold_kb": 10,
            "allow_destructive_cleanup": True,
        }
    )

    catalog_df = load_catalog(sample_path)
    # Garantiza que el caso borde de la marca 'NAN' (B088HPZYZ8) se verifica en Qdrant
    if "B088HPZYZ8" not in set(catalog_df["product_id"]):
        nan_row = _make_mini_catalog().iloc[[0]]
        catalog_df = pd.concat([catalog_df, nan_row], ignore_index=True)

    rng = np.random.default_rng(42)
    vectors = l2_normalize(rng.standard_normal((len(catalog_df), 32)).astype(np.float32))

    try:
        first = ingest_catalog(
            client=client,
            collection_name=temp_collection,
            catalog_df=catalog_df,
            vectors=vectors,
            config=test_cfg,
            batch_size=256,
            wait_ready=True,
            require_indexed=True,
        )
        assert first.points_sent == len(catalog_df)
        assert first.health.points_count == len(catalog_df)
        assert first.health.indexed_vectors_count > 0
        assert first.health.is_green
        assert first.health.is_optimizer_ok
        assert set(first.health.payload_index_fields) >= {"brand", "active"}

        # Segunda pasada: la idempotencia no debe incrementar el recuento
        second = ingest_catalog(
            client=client,
            collection_name=temp_collection,
            catalog_df=catalog_df,
            vectors=vectors,
            config=test_cfg,
            batch_size=256,
            wait_ready=True,
            require_indexed=True,
        )
        assert second.health.points_count == len(catalog_df)
        assert second.health.indexed_vectors_count > 0
        assert second.health.is_green

        # Preservación exacta de la marca comercial 'NAN' en el payload
        nan_record_id = compute_record_id("B088HPZYZ8")
        retrieved = client.retrieve(
            collection_name=temp_collection,
            ids=[nan_record_id],
            with_payload=True,
            with_vectors=False,
        )
        assert len(retrieved) == 1
        assert retrieved[0].payload is not None
        assert retrieved[0].payload["brand"] == "NAN"
        assert "text" not in retrieved[0].payload
    finally:
        delete_collection_safe(client, temp_collection, test_cfg)
        client.close()
