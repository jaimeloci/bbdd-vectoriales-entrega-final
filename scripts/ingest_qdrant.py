"""Ingesta reproducible e idempotente del catálogo en Qdrant desde la caché de embeddings."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.embeddings import load_embedding_matrix  # noqa: E402
from src.preprocessing import TextStrategy, load_catalog  # noqa: E402
from src.qdrant_store import (  # noqa: E402
    DEFAULT_INGEST_BATCH_SIZE,
    create_qdrant_client,
    ingest_catalog,
)


def _slugify(value: str) -> str:
    return value.lower().replace("/", "_").replace("-", "_").replace(".", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ingesta idempotente del catálogo en Qdrant reutilizando la matriz cacheada "
            "en outputs/embeddings_cache/ con verificación SHA-256 de product_ids."
        )
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Usa catalogo_muestra.csv (1.500 productos) y la colección de muestra.",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Sobrescribe el nombre de la colección destino (debe respetar el prefijo).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Sobrescribe EMBEDDING_MODEL para localizar la caché.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=("raw", "clean_html"),
        default="clean_html",
        help="Estrategia de texto asociada a la caché (por defecto: clean_html).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Sobrescribe EMBEDDING_MAX_LENGTH para localizar la caché.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_INGEST_BATCH_SIZE,
        help=f"Tamaño de lote para upsert en Qdrant (por defecto: {DEFAULT_INGEST_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Elimina y recrea la colección (requiere ALLOW_DESTRUCTIVE_CLEANUP=true).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    model_name = args.model or settings.embedding.model_name
    strategy: TextStrategy = args.strategy
    max_length = args.max_length if args.max_length is not None else settings.embedding.max_length

    catalog_filename = "catalogo_muestra.csv" if args.sample else "catalogo_productos.csv.gz"
    scope_tag = "sample1500" if args.sample else "full15k"
    collection_name = args.collection or (
        settings.qdrant.collection_sample if args.sample else settings.qdrant.collection_catalog
    )

    len_tag = f"_len{max_length}" if max_length is not None else ""
    exp_id = f"dense_{_slugify(model_name)}_{strategy}{len_tag}_{scope_tag}"
    cache_prefix = settings.paths.resolve_output("embeddings_cache") / exp_id

    catalog_df = load_catalog(settings.paths.resolve_data(catalog_filename))
    product_ids = catalog_df["product_id"].tolist()

    print(
        f"Cargando caché {cache_prefix.with_suffix('.npy')} "
        f"para {len(catalog_df):,} productos..."
    )
    vectors, _ = load_embedding_matrix(cache_prefix, expected_product_ids=product_ids)

    client = create_qdrant_client(settings.qdrant)
    try:
        report = ingest_catalog(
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
    finally:
        client.close()

    h = report.health
    print("\nIngesta completada en Qdrant:")
    print(f"  Colección:             {report.collection_name}")
    print(f"  Dimensión:             {report.vector_size}")
    print(f"  Puntos enviados:       {report.points_sent:,} ({report.batches_sent} lotes)")
    print(f"  Tiempo upsert:         {report.elapsed_seconds:.3f} s")
    print(f"  points_count:          {h.points_count:,}")
    print(f"  indexed_vectors_count: {h.indexed_vectors_count:,}")
    print(f"  status:                {h.status}")
    print(f"  optimizer_status:      {h.optimizer_status}")
    print(f"  payload_indexes:       {', '.join(h.payload_index_fields)}")


if __name__ == "__main__":
    main()
