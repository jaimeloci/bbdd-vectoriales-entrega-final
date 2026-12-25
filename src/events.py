"""Aplicación de eventos sobre el catálogo en Qdrant, visibilidad e idempotencia."""

import time
from collections.abc import Mapping, Set
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from src.config import DEFAULT_TOP_K, QdrantConfig
from src.embeddings import TextEncoder, as_contiguous_float32, validate_unit_vectors
from src.preprocessing import TextStrategy, build_document_text, verify_uuid_contract
from src.qdrant_store import (
    CollectionHealthReport,
    build_point_payload,
    get_collection_health,
    validate_collection_name,
)
from src.search import QdrantSearcher

type EventOperation = Literal["UPSERT", "DELETE"]
type EventCategory = Literal["insert", "update", "delete"]

VALID_EVENT_OPERATIONS: frozenset[str] = frozenset({"UPSERT", "DELETE"})
REQUIRED_EVENT_COLUMNS: frozenset[str] = frozenset(
    {
        "sequence",
        "event_id",
        "operation",
        "record_id",
        "product_id",
        "title",
        "brand",
        "color",
        "locale",
        "text",
        "catalog_version",
        "active",
    }
)


class EventApplyResult(BaseModel):
    """Resumen operativo de una aplicación secuencial de eventos sobre Qdrant."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    events_processed: int = Field(ge=0)
    upserts_applied: int = Field(ge=0)
    deletes_applied: int = Field(ge=0)
    points_before: int = Field(ge=0)
    points_after: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0.0)


class EventCheck(BaseModel):
    """Verificación de visibilidad por ID y búsqueda vectorial para un producto afectado."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    record_id: str
    category: EventCategory
    expected_present: bool
    expected_version: int | None = None
    found_by_id: bool
    found_by_vector: bool
    vector_rank: int | None = None
    vector_score: float | None = None
    actual_version: int | None = None
    actual_active: bool | None = None
    actual_title: str | None = None
    passed: bool


class EventPassReport(BaseModel):
    """Resultado consolidado de una pasada de eventos y su verificación read-after-write."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    pass_number: int = Field(ge=1)
    events_processed: int = Field(ge=0)
    upserts_applied: int = Field(ge=0)
    deletes_applied: int = Field(ge=0)
    points_before: int = Field(ge=0)
    points_after: int = Field(ge=0)
    expected_points: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0.0)
    inserts_ok: int = Field(ge=0)
    inserts_total: int = Field(ge=0)
    updates_ok: int = Field(ge=0)
    updates_total: int = Field(ge=0)
    deletes_ok: int = Field(ge=0)
    deletes_total: int = Field(ge=0)
    all_passed: bool
    health: CollectionHealthReport
    checks: list[EventCheck]


def validate_events_collection(collection_name: str, config: QdrantConfig) -> None:
    """Valida el prefijo de colección y prohíbe mutar la colección base limpia."""
    validate_collection_name(collection_name, config)
    if collection_name == config.collection_catalog:
        raise ValueError(
            f"No se permite aplicar eventos sobre la colección base limpia "
            f"{config.collection_catalog!r}. Usa una colección aislada como "
            f"{config.collection_events!r}."
        )


def validate_events_dataframe(events_df: pd.DataFrame) -> pd.DataFrame:
    """Valida el contrato de eventos y devuelve una copia ordenada por sequence."""
    missing = REQUIRED_EVENT_COLUMNS - set(events_df.columns)
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en eventos: {sorted(missing)}")
    if events_df.empty:
        raise ValueError("El DataFrame de eventos no puede estar vacío.")

    df = events_df.copy()
    if df["sequence"].isna().any():
        raise ValueError("La columna sequence no puede contener valores nulos.")
    df["sequence"] = df["sequence"].astype(int)
    if df["sequence"].duplicated().any():
        raise ValueError("La columna sequence contiene valores duplicados.")

    invalid_ops = sorted(set(df["operation"].astype(str)) - VALID_EVENT_OPERATIONS)
    if invalid_ops:
        raise ValueError(
            f"Operaciones de evento no soportadas: {invalid_ops}. "
            f"Permitidas: {sorted(VALID_EVENT_OPERATIONS)}."
        )

    uuid_ok, mismatches = verify_uuid_contract(df)
    if not uuid_ok:
        raise ValueError(
            f"El conjunto de eventos contiene {mismatches} registros que no cumplen "
            "UUIDv5(product_id)."
        )

    upsert_mask = df["operation"] == "UPSERT"
    for _, row in df.loc[upsert_mask].iterrows():
        title = row.get("title")
        text = row.get("text")
        if pd.isna(title) or not str(title).strip():
            raise ValueError(
                f"El evento UPSERT {row['event_id']!r} ({row['product_id']!r}) carece de title."
            )
        if pd.isna(text) or not str(text).strip():
            raise ValueError(
                f"El evento UPSERT {row['event_id']!r} ({row['product_id']!r}) carece de text."
            )

    return df.sort_values("sequence", kind="mergesort").reset_index(drop=True)


def apply_catalog_events(
    client: QdrantClient,
    collection_name: str,
    events_df: pd.DataFrame,
    encoder: TextEncoder,
    config: QdrantConfig,
    *,
    text_strategy: TextStrategy = "clean_html",
) -> EventApplyResult:
    """Aplica los eventos en orden estricto de sequence con wait=True y borrado físico."""
    validate_events_collection(collection_name, config)
    ordered_df = validate_events_dataframe(events_df)

    points_before = get_collection_health(client, collection_name).points_count

    upsert_rows = ordered_df.loc[ordered_df["operation"] == "UPSERT"]
    upsert_vectors_by_seq: dict[int, np.ndarray] = {}
    if not upsert_rows.empty:
        texts = [
            build_document_text(row, strategy=text_strategy)
            for _, row in upsert_rows.iterrows()
        ]
        titles = [None if pd.isna(v) else str(v) for v in upsert_rows["title"].tolist()]
        encoded = as_contiguous_float32(encoder.encode_documents(texts, titles=titles))
        if encoded.shape[0] != len(upsert_rows):
            raise ValueError(
                f"Desalineación entre eventos UPSERT ({len(upsert_rows)}) y "
                f"vectores codificados ({encoded.shape[0]})."
            )
        if not validate_unit_vectors(encoded):
            raise ValueError("Los vectores generados para UPSERT deben cumplir norma L2 = 1.0.")

        for idx, seq in enumerate(upsert_rows["sequence"].tolist()):
            upsert_vectors_by_seq[int(seq)] = encoded[idx]

    upserts_applied = 0
    deletes_applied = 0

    t0 = time.perf_counter()
    for row in ordered_df.to_dict(orient="records"):
        operation = str(row["operation"])
        record_id = str(row["record_id"])
        seq = int(row["sequence"])

        if operation == "UPSERT":
            client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id,
                        vector=upsert_vectors_by_seq[seq].tolist(),
                        payload=build_point_payload(row),
                    )
                ],
                wait=True,
            )
            upserts_applied += 1
        else:
            client.delete(
                collection_name=collection_name,
                points_selector=models.PointIdsList(points=[record_id]),
                wait=True,
            )
            deletes_applied += 1
    elapsed = time.perf_counter() - t0

    points_after = get_collection_health(client, collection_name).points_count
    return EventApplyResult(
        collection_name=collection_name,
        events_processed=len(ordered_df),
        upserts_applied=upserts_applied,
        deletes_applied=deletes_applied,
        points_before=points_before,
        points_after=points_after,
        elapsed_seconds=round(elapsed, 3),
    )


def _classify_upsert(
    row: Mapping[str, Any],
    base_product_ids: Set[str] | None,
) -> EventCategory:
    product_id = str(row["product_id"])
    if base_product_ids is not None:
        return "update" if product_id in base_product_ids else "insert"
    return "update" if int(row["catalog_version"]) > 1 else "insert"


def verify_events_state(
    client: QdrantClient,
    collection_name: str,
    events_df: pd.DataFrame,
    encoder: TextEncoder,
    config: QdrantConfig,
    *,
    deleted_probe_vectors: Mapping[str, np.ndarray],
    base_product_ids: Set[str] | None = None,
    top_k: int = DEFAULT_TOP_K,
    hnsw_ef: int | None = None,
) -> list[EventCheck]:
    """Verifica visibilidad inmediata por ID y búsqueda vectorial tras aplicar eventos."""
    validate_events_collection(collection_name, config)
    ordered_df = validate_events_dataframe(events_df)

    final_by_record: dict[str, dict[str, Any]] = {}
    for row in ordered_df.to_dict(orient="records"):
        final_by_record[str(row["record_id"])] = row

    final_rows = sorted(final_by_record.values(), key=lambda r: int(r["sequence"]))
    upsert_rows = [row for row in final_rows if str(row["operation"]) == "UPSERT"]
    delete_rows = [row for row in final_rows if str(row["operation"]) == "DELETE"]

    missing_probes = [
        str(row["product_id"])
        for row in delete_rows
        if str(row["product_id"]) not in deleted_probe_vectors
    ]
    if missing_probes:
        raise ValueError(
            f"Faltan vectores de sonda originales para productos eliminados: {missing_probes}"
        )

    upsert_query_vectors: dict[str, np.ndarray] = {}
    if upsert_rows:
        query_titles = [str(row["title"]) for row in upsert_rows]
        q_mat = as_contiguous_float32(encoder.encode_queries(query_titles))
        for idx, row in enumerate(upsert_rows):
            upsert_query_vectors[str(row["record_id"])] = q_mat[idx]

    searcher = QdrantSearcher(
        client=client,
        collection_name=collection_name,
        config=config,
    )

    checks: list[EventCheck] = []
    for row in final_rows:
        operation = str(row["operation"])
        record_id = str(row["record_id"])
        product_id = str(row["product_id"])

        retrieved = client.retrieve(
            collection_name=collection_name,
            ids=[record_id],
            with_payload=True,
            with_vectors=False,
        )

        if operation == "DELETE":
            found_by_id = len(retrieved) > 0
            raw_payload = retrieved[0].payload if found_by_id and retrieved[0].payload else {}
            hits = searcher.search_vector(
                deleted_probe_vectors[product_id],
                top_k=top_k,
                active_only=False,
                hnsw_ef=hnsw_ef,
            )
            match = next((hit for hit in hits if hit.product_id == product_id), None)
            found_by_vector = match is not None
            checks.append(
                EventCheck(
                    product_id=product_id,
                    record_id=record_id,
                    category="delete",
                    expected_present=False,
                    expected_version=None,
                    found_by_id=found_by_id,
                    found_by_vector=found_by_vector,
                    vector_rank=match.rank if match is not None else None,
                    vector_score=round(match.score, 6) if match is not None else None,
                    actual_version=(
                        int(raw_payload["catalog_version"])
                        if "catalog_version" in raw_payload
                        else None
                    ),
                    actual_active=(
                        bool(raw_payload["active"]) if "active" in raw_payload else None
                    ),
                    actual_title=(
                        str(raw_payload["title"]) if raw_payload.get("title") is not None else None
                    ),
                    passed=(not found_by_id) and (not found_by_vector),
                )
            )
            continue

        category = _classify_upsert(row, base_product_ids)
        expected_payload = build_point_payload(row)
        expected_version = int(expected_payload["catalog_version"])
        expected_active = bool(expected_payload["active"])
        expected_title = expected_payload["title"]
        expected_brand = expected_payload["brand"]

        found_by_id = len(retrieved) == 1 and retrieved[0].payload is not None
        payload = retrieved[0].payload if found_by_id and retrieved[0].payload is not None else {}
        payload_ok = (
            found_by_id
            and payload.get("product_id") == product_id
            and payload.get("catalog_version") == expected_version
            and payload.get("active") is expected_active
            and payload.get("title") == expected_title
            and payload.get("brand") == expected_brand
            and "text" not in payload
        )

        hits = searcher.search_vector(
            upsert_query_vectors[record_id],
            top_k=top_k,
            active_only=False,
            hnsw_ef=hnsw_ef,
        )
        match = next((hit for hit in hits if hit.product_id == product_id), None)
        found_by_vector = match is not None
        search_ok = (
            match is not None
            and match.catalog_version == expected_version
            and match.active is expected_active
            and match.title == expected_title
        )

        checks.append(
            EventCheck(
                product_id=product_id,
                record_id=record_id,
                category=category,
                expected_present=True,
                expected_version=expected_version,
                found_by_id=found_by_id,
                found_by_vector=found_by_vector,
                vector_rank=match.rank if match is not None else None,
                vector_score=round(match.score, 6) if match is not None else None,
                actual_version=(
                    int(payload["catalog_version"]) if "catalog_version" in payload else None
                ),
                actual_active=bool(payload["active"]) if "active" in payload else None,
                actual_title=(
                    str(payload["title"]) if payload.get("title") is not None else None
                ),
                passed=payload_ok and search_ok,
            )
        )

    return checks


def run_event_pass(
    client: QdrantClient,
    collection_name: str,
    events_df: pd.DataFrame,
    encoder: TextEncoder,
    config: QdrantConfig,
    *,
    pass_number: int,
    expected_points: int,
    deleted_probe_vectors: Mapping[str, np.ndarray],
    base_product_ids: Set[str] | None = None,
    text_strategy: TextStrategy = "clean_html",
    top_k: int = DEFAULT_TOP_K,
    hnsw_ef: int | None = None,
) -> EventPassReport:
    """Ejecuta una pasada de eventos y verifica inmediatamente visibilidad y estado final."""
    apply_result = apply_catalog_events(
        client=client,
        collection_name=collection_name,
        events_df=events_df,
        encoder=encoder,
        config=config,
        text_strategy=text_strategy,
    )
    checks = verify_events_state(
        client=client,
        collection_name=collection_name,
        events_df=events_df,
        encoder=encoder,
        config=config,
        deleted_probe_vectors=deleted_probe_vectors,
        base_product_ids=base_product_ids,
        top_k=top_k,
        hnsw_ef=hnsw_ef,
    )
    health = get_collection_health(client, collection_name)

    inserts = [c for c in checks if c.category == "insert"]
    updates = [c for c in checks if c.category == "update"]
    deletes = [c for c in checks if c.category == "delete"]

    all_passed = (
        health.points_count == expected_points
        and health.is_green
        and health.is_optimizer_ok
        and all(c.passed for c in checks)
    )

    return EventPassReport(
        collection_name=collection_name,
        pass_number=pass_number,
        events_processed=apply_result.events_processed,
        upserts_applied=apply_result.upserts_applied,
        deletes_applied=apply_result.deletes_applied,
        points_before=apply_result.points_before,
        points_after=apply_result.points_after,
        expected_points=expected_points,
        elapsed_seconds=apply_result.elapsed_seconds,
        inserts_ok=sum(1 for c in inserts if c.passed),
        inserts_total=len(inserts),
        updates_ok=sum(1 for c in updates if c.passed),
        updates_total=len(updates),
        deletes_ok=sum(1 for c in deletes if c.passed),
        deletes_total=len(deletes),
        all_passed=all_passed,
        health=health,
        checks=checks,
    )
