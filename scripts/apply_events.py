"""Aplicación de eventos reproducible e idempotente del catálogo en colección aislada."""

import argparse
import gc
import os
import platform
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
os.environ.setdefault("FAISS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false" if IS_APPLE_SILICON else "true")

from src.config import DEFAULT_TOP_K, get_settings  # noqa: E402
from src.embeddings import SentenceTransformerEncoder, load_embedding_matrix  # noqa: E402
from src.evaluate import save_json_artifact  # noqa: E402
from src.events import (  # noqa: E402
    EventPassReport,
    run_event_pass,
    validate_events_collection,
    validate_events_dataframe,
)
from src.preprocessing import TextStrategy, load_catalog, load_events  # noqa: E402
from src.qdrant_store import (  # noqa: E402
    DEFAULT_INGEST_BATCH_SIZE,
    create_qdrant_client,
    get_collection_health,
    ingest_catalog,
)


def _slugify(value: str) -> str:
    return value.lower().replace("/", "_").replace("-", "_").replace(".", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Siembra la colección aislada de eventos desde el catálogo base limpio, "
            "aplica eventos_catalogo.csv en orden estricto de sequence durante N pasadas "
            "y verifica visibilidad read-after-write e idempotencia."
        )
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Colección aislada destino (por defecto: aurum_market_events).",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=2,
        help="Número de pasadas completas sobre eventos_catalogo.csv (por defecto: 2).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Sobrescribe EMBEDDING_MODEL para localizar la caché y codificar eventos.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=("raw", "clean_html"),
        default="clean_html",
        help="Estrategia de texto aplicada al catálogo y a los eventos UPSERT.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Sobrescribe EMBEDDING_MAX_LENGTH para localizar la caché y el encoder.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_INGEST_BATCH_SIZE,
        help=f"Tamaño de lote para la siembra inicial (por defecto: {DEFAULT_INGEST_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-K usado en las comprobaciones vectoriales (por defecto: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--hnsw-ef",
        type=int,
        default=None,
        help="Sobrescribe HNSW_SEARCH_EF en las búsquedas de verificación.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recrea la colección de eventos antes de sembrar (exige ALLOW_DESTRUCTIVE_CLEANUP).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.passes < 1:
        raise ValueError("--passes debe ser al menos 1.")

    settings = get_settings()
    collection_name = args.collection or settings.qdrant.collection_events
    validate_events_collection(collection_name, settings.qdrant)

    model_name = args.model or settings.embedding.model_name
    strategy: TextStrategy = args.strategy
    max_length = args.max_length if args.max_length is not None else settings.embedding.max_length
    hnsw_ef = args.hnsw_ef if args.hnsw_ef is not None else settings.qdrant.hnsw_search_ef

    catalog_df = load_catalog(settings.paths.resolve_data("catalogo_productos.csv.gz"))
    events_df = validate_events_dataframe(
        load_events(settings.paths.resolve_data("eventos_catalogo.csv"))
    )

    product_ids = catalog_df["product_id"].tolist()
    base_product_ids = frozenset(product_ids)
    expected_points = len(catalog_df)

    len_tag = f"_len{max_length}" if max_length is not None else ""
    exp_id = f"dense_{_slugify(model_name)}_{strategy}{len_tag}_full15k"
    cache_prefix = settings.paths.resolve_output("embeddings_cache") / exp_id

    print(f"Cargando caché base {cache_prefix.with_suffix('.npy')} ({expected_points:,} items)...")
    vectors, _ = load_embedding_matrix(cache_prefix, expected_product_ids=product_ids)

    idx_by_product_id = {pid: idx for idx, pid in enumerate(product_ids)}
    delete_rows = events_df.loc[events_df["operation"] == "DELETE"]
    deleted_probe_vectors = {}
    for pid in delete_rows["product_id"].tolist():
        if pid not in idx_by_product_id:
            raise ValueError(f"Producto a eliminar {pid!r} no encontrado en el catálogo base.")
        deleted_probe_vectors[pid] = vectors[idx_by_product_id[pid]]

    insert_record_ids = events_df.loc[
        (events_df["operation"] == "UPSERT") & (~events_df["product_id"].isin(base_product_ids)),
        "record_id",
    ].tolist()
    update_record_ids = events_df.loc[
        (events_df["operation"] == "UPSERT") & (events_df["product_id"].isin(base_product_ids)),
        "record_id",
    ].tolist()

    client = create_qdrant_client(settings.qdrant)
    base_collection = settings.qdrant.collection_catalog
    base_points_before: int | None = None
    initial_state: str
    pass_reports: list[EventPassReport] = []
    base_catalog_intact: bool | None = None

    try:
        if client.collection_exists(base_collection):
            base_points_before = get_collection_health(client, base_collection).points_count

        if args.recreate or not client.collection_exists(collection_name):
            print(
                f"Sembrando colección aislada {collection_name!r} "
                f"({expected_points:,} puntos)..."
            )
            ingest_catalog(
                client=client,
                collection_name=collection_name,
                catalog_df=catalog_df,
                vectors=vectors,
                config=settings.qdrant,
                batch_size=args.batch_size,
                recreate=args.recreate,
                wait_ready=True,
                require_indexed=True,
            )
            initial_state = "seeded_clean"
        else:
            existing_health = get_collection_health(client, collection_name)
            if existing_health.points_count == 0:
                print(
                    f"Colección {collection_name!r} vacía; "
                    f"sembrando {expected_points:,} puntos..."
                )
                ingest_catalog(
                    client=client,
                    collection_name=collection_name,
                    catalog_df=catalog_df,
                    vectors=vectors,
                    config=settings.qdrant,
                    batch_size=args.batch_size,
                    recreate=False,
                    wait_ready=True,
                    require_indexed=True,
                )
                initial_state = "seeded_from_empty"
            elif existing_health.points_count == expected_points:
                if not existing_health.is_green or existing_health.indexed_vectors_count <= 0:
                    raise RuntimeError(
                        f"La colección {collection_name!r} no está lista/indexada: "
                        f"{existing_health.model_dump()}"
                    )
                already_mutated = bool(
                    insert_record_ids
                    and client.retrieve(
                        collection_name=collection_name,
                        ids=[insert_record_ids[0]],
                        with_payload=False,
                        with_vectors=False,
                    )
                )
                initial_state = (
                    "existing_already_mutated" if already_mutated else "existing_clean"
                )
            else:
                raise RuntimeError(
                    f"La colección {collection_name!r} tiene {existing_health.points_count:,} "
                    f"puntos (se esperaban {expected_points:,}). Relanza con --recreate "
                    "(con ALLOW_DESTRUCTIVE_CLEANUP=true) para reconstruirla limpia."
                )

        encoder = SentenceTransformerEncoder(
            model_name=model_name,
            device=settings.embedding.device,
            batch_size=settings.embedding.batch_size,
            max_length=max_length,
            show_progress_bar=False,
        )
        try:
            for pass_number in range(1, args.passes + 1):
                report = run_event_pass(
                    client=client,
                    collection_name=collection_name,
                    events_df=events_df,
                    encoder=encoder,
                    config=settings.qdrant,
                    pass_number=pass_number,
                    expected_points=expected_points,
                    deleted_probe_vectors=deleted_probe_vectors,
                    base_product_ids=base_product_ids,
                    text_strategy=strategy,
                    top_k=args.top_k,
                    hnsw_ef=hnsw_ef,
                )
                pass_reports.append(report)
        finally:
            del encoder
            gc.collect()

        if base_points_before is not None:
            base_health_after = get_collection_health(client, base_collection)
            leaked_inserts = (
                client.retrieve(
                    collection_name=base_collection,
                    ids=insert_record_ids,
                    with_payload=False,
                    with_vectors=False,
                )
                if insert_record_ids
                else []
            )
            base_updates = (
                client.retrieve(
                    collection_name=base_collection,
                    ids=update_record_ids,
                    with_payload=True,
                    with_vectors=False,
                )
                if update_record_ids
                else []
            )
            updates_still_v1 = len(base_updates) == len(update_record_ids) and all(
                rec.payload is not None and rec.payload.get("catalog_version") == 1
                for rec in base_updates
            )
            base_catalog_intact = (
                base_health_after.points_count == base_points_before == expected_points
                and len(leaked_inserts) == 0
                and updates_still_v1
            )
    finally:
        client.close()

    idempotent = (
        all(rep.all_passed for rep in pass_reports)
        and all(rep.health.indexed_vectors_count > 0 for rep in pass_reports)
        and len({rep.points_after for rep in pass_reports}) == 1
    )

    trace_path = (
        settings.paths.resolve_output("experiments")
        / f"catalog_events_{collection_name}.json"
    )
    trace_payload: dict[str, Any] = {
        "collection_name": collection_name,
        "base_collection_name": base_collection,
        "base_catalog_intact": base_catalog_intact,
        "initial_state": initial_state,
        "model_name": model_name,
        "text_strategy": strategy,
        "max_length": max_length,
        "top_k": args.top_k,
        "hnsw_search_ef": hnsw_ef,
        "num_passes": args.passes,
        "idempotent": idempotent,
        "passes": [rep.model_dump() for rep in pass_reports],
    }
    save_json_artifact(trace_payload, trace_path)

    print("\nEjecución de mutaciones y verificación completada:")
    print(f"  Colección eventos:     {collection_name} (estado inicial: {initial_state})")
    for rep in pass_reports:
        print(
            f"  Pasada {rep.pass_number}:              "
            f"puntos {rep.points_before:,} -> {rep.points_after:,} | "
            f"altas {rep.inserts_ok}/{rep.inserts_total} | "
            f"updates {rep.updates_ok}/{rep.updates_total} | "
            f"bajas {rep.deletes_ok}/{rep.deletes_total} | "
            f"tiempo {rep.elapsed_seconds:.3f} s | ok={rep.all_passed}"
        )
    print(f"  Idempotencia global:   {idempotent}")
    print(f"  Catálogo base intacto: {base_catalog_intact}")
    print(f"  Traza guardada en:     {trace_path}")

    if not idempotent or base_catalog_intact is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
