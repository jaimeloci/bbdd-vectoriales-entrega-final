"""Tests unitarios y de integración para mutaciones, visibilidad e idempotencia en Qdrant."""

import hashlib
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qdrant_client import models

from src.config import QdrantConfig, Settings, get_settings
from src.embeddings import EmbeddingModelContract, encode_catalog_dataframe
from src.events import (
    apply_catalog_events,
    run_event_pass,
    validate_events_collection,
    validate_events_dataframe,
    verify_events_state,
)
from src.preprocessing import compute_record_id, load_catalog, load_events
from src.qdrant_store import (
    create_qdrant_client,
    delete_collection_safe,
    ingest_catalog,
)

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


class _DeterministicHashEncoder:
    """Encoder determinista ligero (norma L2 = 1.0) para pruebas sin carga de modelo."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim
        self._contract = EmbeddingModelContract(model_name="fake-hash-encoder")
        self.encoded_documents: list[str] = []
        self.encoded_queries: list[str] = []

    @property
    def model_name(self) -> str:
        return self._contract.model_name

    @property
    def contract(self) -> EmbeddingModelContract:
        return self._contract

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def effective_max_length(self) -> int:
        return self._contract.recommended_max_length

    def _hash_encode(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                mat[row_idx, 0] = 1.0
                continue
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
                bucket = int.from_bytes(digest, "little") % self._dim
                sign = 1.0 if (digest[0] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm == 0.0:
                mat[row_idx, 0] = 1.0
            else:
                mat[row_idx] /= norm
        return np.ascontiguousarray(mat, dtype=np.float32)

    def encode_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.encoded_queries.extend(queries)
        return self._hash_encode(queries)

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.encoded_documents.extend(texts)
        return self._hash_encode(texts)

    def encode_duplicates(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        return self._hash_encode(texts)

    def metadata(self) -> dict[str, object]:
        return {"model_name": self.model_name, "embedding_dim": self._dim}


class _FakeEventsClient:
    """Doble de prueba para inspeccionar el orden exacto de mutaciones y búsquedas."""

    def __init__(self, *, initial_points: int = 2) -> None:
        self.points_count = initial_points
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.retrieve_map: dict[str, list[Any]] = {}
        self.query_points_results: list[Any] = []

    def get_collection(self, collection_name: str) -> Any:
        return SimpleNamespace(
            status="green",
            optimizer_status="ok",
            points_count=self.points_count,
            indexed_vectors_count=self.points_count,
            payload_schema={"brand": {}, "active": {}},
        )

    def upsert(self, **kwargs: Any) -> None:
        self.calls.append(("upsert", kwargs))

    def delete(self, **kwargs: Any) -> None:
        self.calls.append(("delete", kwargs))

    def retrieve(self, **kwargs: Any) -> list[Any]:
        self.calls.append(("retrieve", kwargs))
        ids = kwargs.get("ids", [])
        if ids and str(ids[0]) in self.retrieve_map:
            return self.retrieve_map[str(ids[0])]
        return []

    def query_points(self, **kwargs: Any) -> Any:
        self.calls.append(("query_points", kwargs))
        return SimpleNamespace(points=self.query_points_results)


def _sample_mini_events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sequence": 3,
                "event_id": "EVT-003",
                "operation": "UPSERT",
                "record_id": compute_record_id("AURUM-NEW-001"),
                "product_id": "AURUM-NEW-001",
                "title": "Taladro compacto 24 V",
                "brand": "Aurum Tools",
                "color": "rojo",
                "locale": "es",
                "text": "Taladro compacto 24 V. Marca: Aurum Tools.",
                "catalog_version": 1,
                "active": True,
            },
            {
                "sequence": 1,
                "event_id": "EVT-001",
                "operation": "UPSERT",
                "record_id": compute_record_id("B088HPZYZ8"),
                "product_id": "B088HPZYZ8",
                "title": "Nan ExpertPRO sin lactosa - ficha revisada",
                "brand": "NAN",
                "color": None,
                "locale": "es",
                "text": "<p>Fórmula infantil sin lactosa</p>. Estado del catálogo: ficha revisada",
                "catalog_version": 2,
                "active": True,
            },
            {
                "sequence": 2,
                "event_id": "EVT-002",
                "operation": "DELETE",
                "record_id": compute_record_id("B081JP8CC6"),
                "product_id": "B081JP8CC6",
                "title": None,
                "brand": None,
                "color": None,
                "locale": "es",
                "text": None,
                "catalog_version": 2,
                "active": False,
            },
        ]
    )


# --- 1. Pruebas unitarias (sin dependencia de Docker) ---


def test_validate_events_collection_blocks_base_catalog_and_invalid_prefix() -> None:
    cfg = QdrantConfig()

    validate_events_collection(cfg.collection_events, cfg)

    with pytest.raises(ValueError, match="colección base limpia"):
        validate_events_collection(cfg.collection_catalog, cfg)

    with pytest.raises(ValueError, match="debe empezar por"):
        validate_events_collection("coleccion_ajena_events", cfg)


def test_validate_events_dataframe_sorts_and_rejects_broken_contracts() -> None:
    shuffled = _sample_mini_events()
    ordered = validate_events_dataframe(shuffled)
    assert ordered["sequence"].tolist() == [1, 2, 3]

    dup_seq = shuffled.copy()
    dup_seq.loc[0, "sequence"] = 1
    with pytest.raises(ValueError, match="sequence contiene valores duplicados"):
        validate_events_dataframe(dup_seq)

    bad_op = shuffled.copy()
    bad_op.loc[0, "operation"] = "UPDATE"
    with pytest.raises(ValueError, match="Operaciones de evento no soportadas"):
        validate_events_dataframe(bad_op)

    bad_uuid = shuffled.copy()
    bad_uuid.loc[0, "record_id"] = "00000000-0000-0000-0000-000000000000"
    with pytest.raises(ValueError, match="UUIDv5"):
        validate_events_dataframe(bad_uuid)

    empty_text = shuffled.copy()
    empty_text.loc[0, "text"] = ""
    with pytest.raises(ValueError, match="carece de text"):
        validate_events_dataframe(empty_text)


def test_apply_catalog_events_enforces_sequence_order_wait_true_and_clean_html() -> None:
    cfg = QdrantConfig()
    fake = _FakeEventsClient(initial_points=10)
    encoder = _DeterministicHashEncoder(dim=32)

    result = apply_catalog_events(
        client=fake,  # type: ignore[arg-type]
        collection_name=cfg.collection_events,
        events_df=_sample_mini_events(),
        encoder=encoder,
        config=cfg,
        text_strategy="clean_html",
    )

    assert result.events_processed == 3
    assert result.upserts_applied == 2
    assert result.deletes_applied == 1

    # Orden estricto por sequence: 1 (UPSERT B088HPZYZ8), 2 (DELETE B081JP8CC6), 3 (UPSERT NEW)
    assert [name for name, _ in fake.calls] == ["upsert", "delete", "upsert"]

    first_upsert = fake.calls[0][1]
    assert first_upsert["wait"] is True
    first_point = first_upsert["points"][0]
    assert first_point.id == compute_record_id("B088HPZYZ8")
    assert first_point.payload["brand"] == "NAN"
    assert first_point.payload["catalog_version"] == 2
    assert "text" not in first_point.payload
    assert "<p>" not in encoder.encoded_documents[0]

    delete_call = fake.calls[1][1]
    assert delete_call["wait"] is True
    assert delete_call["points_selector"] == models.PointIdsList(
        points=[compute_record_id("B081JP8CC6")]
    )

    second_upsert = fake.calls[2][1]
    assert second_upsert["wait"] is True
    assert second_upsert["points"][0].id == compute_record_id("AURUM-NEW-001")


def test_verify_events_state_detects_soft_delete_leak_in_vector_search() -> None:
    cfg = QdrantConfig()
    encoder = _DeterministicHashEncoder(dim=16)
    delete_only_df = _sample_mini_events().loc[lambda d: d["operation"] == "DELETE"].copy()
    deleted_pid = "B081JP8CC6"
    deleted_rid = compute_record_id(deleted_pid)
    probe_vec = encoder.encode_documents(["producto borrado"])[0]

    # Simula un punto no borrado físicamente (aparece en búsqueda vectorial con active=False)
    fake = _FakeEventsClient(initial_points=1)
    fake.query_points_results = [
        SimpleNamespace(
            id=deleted_rid,
            score=0.9999,
            payload={
                "product_id": deleted_pid,
                "title": "Producto aún vivo",
                "brand": "Marca",
                "color": None,
                "catalog_version": 2,
                "active": False,
            },
        )
    ]

    checks = verify_events_state(
        client=fake,  # type: ignore[arg-type]
        collection_name=cfg.collection_events,
        events_df=delete_only_df,
        encoder=encoder,
        config=cfg,
        deleted_probe_vectors={deleted_pid: probe_vec},
    )

    assert len(checks) == 1
    assert checks[0].category == "delete"
    assert checks[0].found_by_id is False
    assert checks[0].found_by_vector is True
    assert checks[0].passed is False

    query_calls = [kwargs for name, kwargs in fake.calls if name == "query_points"]
    assert len(query_calls) == 1
    assert query_calls[0]["query_filter"] is None


# --- 2. Prueba de integración contra Qdrant local en Docker ---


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


def test_qdrant_live_events_two_passes_idempotency_and_visibility(settings: Settings) -> None:
    catalog_path: Path = settings.paths.resolve_data("catalogo_productos.csv.gz")
    events_path: Path = settings.paths.resolve_data("eventos_catalogo.csv")
    if not catalog_path.exists() or not events_path.exists():
        pytest.skip("Datos de catálogo o eventos no disponibles localmente.")

    client = _require_live_qdrant(settings)
    temp_collection = f"{settings.qdrant.collection_prefix}test_events_{uuid.uuid4().hex[:8]}"
    test_cfg = settings.qdrant.model_copy(
        update={
            "allow_destructive_cleanup": True,
        }
    )

    full_catalog_df = load_catalog(catalog_path)
    events_df = load_events(events_path)

    # Subconjunto base: los 16 productos existentes afectados + 10 controles (incluyendo marca NAN)
    affected_existing_ids = set(events_df["product_id"]).intersection(
        set(full_catalog_df["product_id"])
    )
    assert len(affected_existing_ids) == 16

    control_df = full_catalog_df.loc[
        (~full_catalog_df["product_id"].isin(affected_existing_ids))
        & (full_catalog_df["product_id"] != "B088HPZYZ8")
    ].head(9)
    nan_df = full_catalog_df.loc[full_catalog_df["product_id"] == "B088HPZYZ8"]
    affected_df = full_catalog_df.loc[full_catalog_df["product_id"].isin(affected_existing_ids)]
    mini_catalog_df = pd.concat([affected_df, nan_df, control_df], ignore_index=True)

    encoder = _DeterministicHashEncoder(dim=128)
    base_vectors = encode_catalog_dataframe(encoder, mini_catalog_df, strategy="clean_html")
    base_product_ids = frozenset(mini_catalog_df["product_id"].tolist())
    expected_points = len(mini_catalog_df)

    idx_by_pid = {pid: idx for idx, pid in enumerate(mini_catalog_df["product_id"].tolist())}
    deleted_pids = events_df.loc[events_df["operation"] == "DELETE", "product_id"].tolist()
    deleted_probe_vectors = {pid: base_vectors[idx_by_pid[pid]] for pid in deleted_pids}

    try:
        ingest_catalog(
            client=client,
            collection_name=temp_collection,
            catalog_df=mini_catalog_df,
            vectors=base_vectors,
            config=test_cfg,
            batch_size=64,
            wait_ready=True,
            require_indexed=False,
        )

        pass1 = run_event_pass(
            client=client,
            collection_name=temp_collection,
            events_df=events_df,
            encoder=encoder,
            config=test_cfg,
            pass_number=1,
            expected_points=expected_points,
            deleted_probe_vectors=deleted_probe_vectors,
            base_product_ids=base_product_ids,
            top_k=10,
        )
        assert pass1.all_passed is True
        assert pass1.points_before == expected_points
        assert pass1.points_after == expected_points
        assert pass1.upserts_applied == 16
        assert pass1.deletes_applied == 8
        assert pass1.inserts_ok == 8
        assert pass1.inserts_total == 8
        assert pass1.updates_ok == 8
        assert pass1.updates_total == 8
        assert pass1.deletes_ok == 8
        assert pass1.deletes_total == 8

        # Segunda pasada completa: recuento neto y estado deben ser estrictamente idempotentes
        pass2 = run_event_pass(
            client=client,
            collection_name=temp_collection,
            events_df=events_df,
            encoder=encoder,
            config=test_cfg,
            pass_number=2,
            expected_points=expected_points,
            deleted_probe_vectors=deleted_probe_vectors,
            base_product_ids=base_product_ids,
            top_k=10,
        )
        assert pass2.all_passed is True
        assert pass2.points_before == expected_points
        assert pass2.points_after == expected_points
        assert pass2.inserts_ok == 8
        assert pass2.updates_ok == 8
        assert pass2.deletes_ok == 8

        # Producto de control intacto (preservación de marca 'NAN' y catalog_version=1)
        nan_record = client.retrieve(
            collection_name=temp_collection,
            ids=[compute_record_id("B088HPZYZ8")],
            with_payload=True,
            with_vectors=False,
        )
        assert len(nan_record) == 1
        assert nan_record[0].payload is not None
        assert nan_record[0].payload["brand"] == "NAN"
        assert nan_record[0].payload["catalog_version"] == 1
    finally:
        delete_collection_safe(client, temp_collection, test_cfg)
        client.close()
