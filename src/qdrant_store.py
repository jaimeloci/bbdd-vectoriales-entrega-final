"""Gestión de colecciones Qdrant, índices de payload e ingesta idempotente."""

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models

from src.config import QdrantConfig
from src.embeddings import as_contiguous_float32, validate_unit_vectors
from src.preprocessing import verify_uuid_contract

DEFAULT_INGEST_BATCH_SIZE: int = 256

PAYLOAD_FIELDS: tuple[str, ...] = (
    "product_id",
    "title",
    "brand",
    "color",
    "locale",
    "catalog_version",
    "active",
)


class CollectionHealthReport(BaseModel):
    """Resumen verificable del estado de una colección en Qdrant."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    status: str
    optimizer_status: str
    points_count: int = Field(ge=0)
    indexed_vectors_count: int = Field(ge=0)
    payload_index_fields: tuple[str, ...]

    @property
    def is_green(self) -> bool:
        return self.status.lower() == "green"

    @property
    def is_optimizer_ok(self) -> bool:
        return self.optimizer_status.lower() == "ok"


class IngestReport(BaseModel):
    """Resultado trazable de una operación de ingesta por lotes en Qdrant."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    vector_size: int = Field(gt=0)
    points_sent: int = Field(ge=0)
    batches_sent: int = Field(ge=0)
    batch_size: int = Field(gt=0)
    elapsed_seconds: float = Field(ge=0.0)
    health: CollectionHealthReport


def create_qdrant_client(
    config: QdrantConfig,
    *,
    prefer_grpc: bool = False,
) -> QdrantClient:
    """Crea un cliente nativo de Qdrant a partir de QdrantConfig."""
    return QdrantClient(
        host=config.host,
        port=config.port,
        grpc_port=config.grpc_port,
        api_key=config.api_key,
        timeout=config.timeout_seconds,
        prefer_grpc=prefer_grpc,
    )


def validate_collection_name(collection_name: str, config: QdrantConfig) -> None:
    """Comprueba que la colección pertenece al prefijo reservado del proyecto."""
    if not collection_name.startswith(config.collection_prefix):
        raise ValueError(
            f"La colección {collection_name!r} debe empezar por el prefijo "
            f"{config.collection_prefix!r}."
        )


def delete_collection_safe(
    client: QdrantClient,
    collection_name: str,
    config: QdrantConfig,
) -> bool:
    """Elimina una colección solo si el prefijo es válido y el guardrail lo permite."""
    validate_collection_name(collection_name, config)
    if not config.allow_destructive_cleanup:
        raise PermissionError(
            "Borrado de colecciones bloqueado: ALLOW_DESTRUCTIVE_CLEANUP=false. "
            "Habilítalo explícitamente si deseas recrear o eliminar la colección."
        )
    if not client.collection_exists(collection_name=collection_name):
        return False
    client.delete_collection(collection_name=collection_name)
    return True


def ensure_payload_indexes(
    client: QdrantClient,
    collection_name: str,
) -> None:
    """Crea los índices de payload requeridos para HNSW filtrable antes de ingestar."""
    client.create_payload_index(
        collection_name=collection_name,
        field_name="brand",
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="active",
        field_schema=models.PayloadSchemaType.BOOL,
        wait=True,
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    config: QdrantConfig,
    *,
    recreate: bool = False,
) -> bool:
    """
    Asegura que la colección existe con HNSW filtrable y payload indexes creados.

    Orden obligatorio: crear colección -> crear payload indexes (brand, active) -> ingestar.
    Devuelve True si la colección se creó en esta llamada, False si ya existía.
    """
    if vector_size <= 0:
        raise ValueError("vector_size debe ser mayor que 0.")
    validate_collection_name(collection_name, config)

    if recreate:
        delete_collection_safe(client, collection_name, config)

    created = False
    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=config.hnsw_m,
                ef_construct=config.hnsw_ef_construct,
                full_scan_threshold=config.hnsw_full_scan_threshold,
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=config.indexing_threshold_kb,
            ),
        )
        created = True

    ensure_payload_indexes(client, collection_name)
    return created


def _clean_optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text if text != "" else None


def build_point_payload(row: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    """Construye el payload del punto excluyendo el campo text y preservando 'NAN'."""
    return {
        "product_id": str(row["product_id"]).strip(),
        "title": _clean_optional_str(row.get("title")),
        "brand": _clean_optional_str(row.get("brand")),
        "color": _clean_optional_str(row.get("color")),
        "locale": _clean_optional_str(row.get("locale")),
        "catalog_version": int(row["catalog_version"]),
        "active": bool(row["active"]),
    }


def _normalize_enum_or_status(value: object) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def get_collection_health(
    client: QdrantClient,
    collection_name: str,
) -> CollectionHealthReport:
    """Inspecciona el estado operativo, recuento e indexación HNSW de la colección."""
    info = client.get_collection(collection_name=collection_name)

    raw_opt = info.optimizer_status
    if isinstance(raw_opt, str):
        optimizer_status = raw_opt
    elif hasattr(raw_opt, "value"):
        optimizer_status = str(raw_opt.value)
    elif hasattr(raw_opt, "error"):
        optimizer_status = f"error: {raw_opt.error}"
    else:
        optimizer_status = str(raw_opt)

    payload_schema = info.payload_schema or {}
    return CollectionHealthReport(
        collection_name=collection_name,
        status=_normalize_enum_or_status(info.status),
        optimizer_status=optimizer_status,
        points_count=int(info.points_count or 0),
        indexed_vectors_count=int(info.indexed_vectors_count or 0),
        payload_index_fields=tuple(sorted(payload_schema.keys())),
    )


def wait_for_collection_ready(
    client: QdrantClient,
    collection_name: str,
    *,
    expected_points: int | None = None,
    require_indexed: bool = True,
    timeout_seconds: float = 60.0,
    poll_interval: float = 0.5,
) -> CollectionHealthReport:
    """Espera a que la colección alcance estado green, optimizador ok e índice HNSW listo."""
    deadline = time.monotonic() + timeout_seconds
    last_report = get_collection_health(client, collection_name)

    while True:
        points_ok = expected_points is None or last_report.points_count == expected_points
        indexed_ok = (not require_indexed) or (last_report.indexed_vectors_count > 0)
        if last_report.is_green and last_report.is_optimizer_ok and points_ok and indexed_ok:
            return last_report

        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"La colección {collection_name!r} no alcanzó estado listo en "
                f"{timeout_seconds:.1f}s. Último estado: {last_report.model_dump()}"
            )

        time.sleep(poll_interval)
        last_report = get_collection_health(client, collection_name)


def ingest_catalog(
    client: QdrantClient,
    collection_name: str,
    catalog_df: pd.DataFrame,
    vectors: np.ndarray,
    config: QdrantConfig,
    *,
    batch_size: int = DEFAULT_INGEST_BATCH_SIZE,
    recreate: bool = False,
    wait_ready: bool = True,
    require_indexed: bool = True,
    ready_timeout_seconds: float = 60.0,
) -> IngestReport:
    """Ejecuta la ingesta idempotente por lotes en Qdrant usando record_id (UUIDv5)."""
    if batch_size <= 0:
        raise ValueError("batch_size debe ser mayor que 0.")

    matrix = as_contiguous_float32(vectors)
    if len(catalog_df) != matrix.shape[0]:
        raise ValueError(
            f"Desalineación entre catálogo ({len(catalog_df)} filas) y matriz de vectores "
            f"({matrix.shape[0]} filas)."
        )
    if not validate_unit_vectors(matrix):
        raise ValueError("Los vectores a ingestar deben cumplir norma L2 = 1.0.")

    uuid_ok, mismatches = verify_uuid_contract(catalog_df)
    if not uuid_ok:
        raise ValueError(
            f"El catálogo contiene {mismatches} registros que no cumplen UUIDv5(product_id)."
        )

    vector_size = int(matrix.shape[1])
    ensure_collection(
        client=client,
        collection_name=collection_name,
        vector_size=vector_size,
        config=config,
        recreate=recreate,
    )

    records = catalog_df.to_dict(orient="records")
    total_points = len(records)
    batches_sent = 0

    t0 = time.perf_counter()
    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        batch_points = [
            models.PointStruct(
                id=str(records[idx]["record_id"]),
                vector=matrix[idx].tolist(),
                payload=build_point_payload(records[idx]),
            )
            for idx in range(start, end)
        ]
        client.upsert(
            collection_name=collection_name,
            points=batch_points,
            wait=True,
        )
        batches_sent += 1

    elapsed = time.perf_counter() - t0

    if wait_ready:
        health = wait_for_collection_ready(
            client,
            collection_name,
            expected_points=total_points,
            require_indexed=require_indexed and total_points >= config.hnsw_full_scan_threshold,
            timeout_seconds=ready_timeout_seconds,
        )
    else:
        health = get_collection_health(client, collection_name)

    return IngestReport(
        collection_name=collection_name,
        vector_size=vector_size,
        points_sent=total_points,
        batches_sent=batches_sent,
        batch_size=batch_size,
        elapsed_seconds=round(elapsed, 3),
        health=health,
    )
