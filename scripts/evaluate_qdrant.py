"""Evaluación integral en Qdrant: fidelidad ANN, latencia, filtros y entrega ciega."""

import argparse
import gc
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
os.environ.setdefault("FAISS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false" if IS_APPLE_SILICON else "true")

from src.config import DEFAULT_TOP_K, get_settings  # noqa: E402
from src.embeddings import SentenceTransformerEncoder, load_embedding_matrix  # noqa: E402
from src.evaluate import (  # noqa: E402
    benchmark_qdrant_latency,
    evaluate_ann_fidelity,
    evaluate_rankings,
    export_search_results_csv,
    load_qrels,
    save_experiment_trace,
    save_json_artifact,
)
from src.oracle_flat import FaissFlatOracle  # noqa: E402
from src.preprocessing import TextStrategy, load_catalog, load_csv_safe  # noqa: E402
from src.qdrant_store import create_qdrant_client, get_collection_health  # noqa: E402
from src.search import QdrantSearcher, rankings_from_results  # noqa: E402


def _slugify(value: str) -> str:
    return value.lower().replace("/", "_").replace("-", "_").replace(".", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa Qdrant HNSW frente a FAISS Flat (Recall@10_ANN y latencia p50/p95), "
            "valida las 4 consultas filtradas y exporta los artefactos de entrega."
        )
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Colección base en Qdrant (por defecto: aurum_market_catalog).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=("raw", "clean_html"),
        default="clean_html",
        help="Estrategia de texto asociada a la caché de embeddings.",
    )
    parser.add_argument(
        "--hnsw-ef",
        type=int,
        default=None,
        help="Sobrescribe HNSW_SEARCH_EF para las consultas en Qdrant.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Iteraciones de calentamiento previas al benchmark de latencia.",
    )
    parser.add_argument(
        "--measured-runs",
        type=int,
        default=50,
        help="Repeticiones medidas para calcular latencias p50 y p95.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    collection_name = args.collection or settings.qdrant.collection_catalog
    model_name = settings.embedding.model_name
    strategy: TextStrategy = args.strategy
    max_length = settings.embedding.max_length
    hnsw_ef = args.hnsw_ef if args.hnsw_ef is not None else settings.qdrant.hnsw_search_ef

    len_tag = f"_len{max_length}" if max_length is not None else ""
    cache_id = f"dense_{_slugify(model_name)}_{strategy}{len_tag}_full15k"
    cache_prefix = settings.paths.resolve_output("embeddings_cache") / cache_id

    catalog_df = load_catalog(settings.paths.resolve_data("catalogo_productos.csv.gz"))
    product_ids = catalog_df["product_id"].tolist()
    corpus_vecs, cache_meta = load_embedding_matrix(
        cache_prefix, expected_product_ids=product_ids
    )

    dev_queries_df = load_csv_safe(settings.paths.resolve_data("consultas_desarrollo.csv"))
    qrels_by_query = load_qrels(settings.paths.resolve_data("relevancias_desarrollo.csv"))
    filtered_df = load_csv_safe(settings.paths.resolve_data("consultas_filtradas.csv"))
    eval_queries_df = load_csv_safe(settings.paths.resolve_data("consultas_evaluacion.csv"))

    encoder = SentenceTransformerEncoder(
        model_name=model_name,
        device=settings.embedding.device,
        batch_size=settings.embedding.batch_size,
        max_length=max_length,
        show_progress_bar=False,
    )
    try:
        dev_vecs = encoder.encode_queries(dev_queries_df["query_text"].tolist())
        filtered_vecs = encoder.encode_queries(filtered_df["query_text"].tolist())
        eval_vecs = encoder.encode_queries(eval_queries_df["query_text"].tolist())
        encoder_meta = encoder.metadata()
    finally:
        del encoder
        gc.collect()

    oracle = FaissFlatOracle.from_catalog(
        corpus_vecs,
        catalog_df,
        num_threads=settings.embedding.faiss_num_threads,
    )
    exact_dev_rankings = oracle.search_batch(dev_queries_df, dev_vecs, top_k=DEFAULT_TOP_K)
    oracle_latency = oracle.benchmark_latency(
        dev_vecs,
        top_k=DEFAULT_TOP_K,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )

    client = create_qdrant_client(settings.qdrant)
    try:
        health = get_collection_health(client, collection_name)
        if health.points_count != len(catalog_df):
            raise RuntimeError(
                f"La colección {collection_name!r} tiene {health.points_count} puntos "
                f"(se esperaban {len(catalog_df)})."
            )
        if health.indexed_vectors_count <= 0 or not health.is_green:
            raise RuntimeError(
                f"La colección {collection_name!r} no está indexada y en estado green: "
                f"{health.model_dump()}"
            )

        searcher = QdrantSearcher(
            client=client,
            collection_name=collection_name,
            config=settings.qdrant,
        )

        # 1. Evaluación de calidad ESCI y fidelidad Recall@10_ANN en desarrollo
        qdrant_dev_results = searcher.search_batch_vectors(
            dev_queries_df,
            dev_vecs,
            top_k=DEFAULT_TOP_K,
            id_column="query_id",
            hnsw_ef=hnsw_ef,
        )
        qdrant_dev_rankings = rankings_from_results(qdrant_dev_results)
        dev_summary = evaluate_rankings(qdrant_dev_rankings, qrels_by_query, k=DEFAULT_TOP_K)
        ann_fidelity = evaluate_ann_fidelity(
            qdrant_dev_rankings, exact_dev_rankings, k=DEFAULT_TOP_K
        )

        # 2. Benchmark de latencia en Qdrant en régimen estacionario
        qdrant_latency = benchmark_qdrant_latency(
            searcher,
            dev_vecs,
            top_k=DEFAULT_TOP_K,
            warmup_runs=args.warmup_runs,
            measured_runs=args.measured_runs,
            hnsw_ef=hnsw_ef,
        )

        # 3. Validación determinista de las 4 consultas filtradas por marca (0 fugas)
        filtered_checks: list[dict[str, object]] = []
        total_leaks = 0
        for idx, (_, row) in enumerate(filtered_df.iterrows()):
            expected_brand = str(row["filter_value"])
            hits = searcher.search_vector(
                filtered_vecs[idx],
                top_k=DEFAULT_TOP_K,
                brand_filter=expected_brand,
                active_only=True,
                hnsw_ef=hnsw_ef,
            )
            leaks = sum(1 for h in hits if h.brand != expected_brand)
            total_leaks += leaks
            filtered_checks.append(
                {
                    "workload_id": str(row["workload_id"]),
                    "brand": expected_brand,
                    "returned": len(hits),
                    "leaks": leaks,
                }
            )
        if total_leaks > 0:
            raise AssertionError(f"Se detectaron {total_leaks} fugas en consultas filtradas.")

        # 4. Inferencia ciega sobre consultas_evaluacion.csv (12 x 10 = 120 filas)
        eval_results = searcher.search_batch_vectors(
            eval_queries_df,
            eval_vecs,
            top_k=DEFAULT_TOP_K,
            id_column="evaluation_id",
            hnsw_ef=hnsw_ef,
        )
    finally:
        client.close()

    # Exportación de artefactos obligatorios
    metrics_path = settings.paths.resolve_output("metricas_desarrollo.json")
    metrics_payload: dict[str, object] = {
        "ndcg_at_10": round(dev_summary.ndcg_at_k, 6),
        "recall_at_10": round(dev_summary.recall_at_k, 6),
        "mrr_at_10": round(dev_summary.mrr_at_k, 6),
        "judged_coverage_at_10": round(dev_summary.judged_coverage_at_k, 6),
        "recall_at_10_ann": round(ann_fidelity.mean_recall_at_k_ann, 6),
        "min_recall_at_10_ann": round(ann_fidelity.min_recall_at_k_ann, 6),
        "latency_p50_ms": round(qdrant_latency.p50_ms, 4),
        "latency_p95_ms": round(qdrant_latency.p95_ms, 4),
        "oracle_latency_p50_ms": round(oracle_latency.p50_ms, 4),
        "oracle_latency_p95_ms": round(oracle_latency.p95_ms, 4),
        "filtered_queries_checked": len(filtered_checks),
        "filtered_brand_leaks": total_leaks,
    }
    save_json_artifact(metrics_payload, metrics_path)

    results_csv_path = settings.paths.resolve_output("resultados_busqueda.csv")
    export_search_results_csv(
        eval_results,
        results_csv_path,
        ordered_eval_ids=eval_queries_df["evaluation_id"].tolist(),
        top_k=DEFAULT_TOP_K,
    )

    final_config_path = settings.paths.resolve_output("final_config.json")
    final_config_payload: dict[str, object] = {
        "embedding": {
            **encoder_meta,
            "text_strategy": strategy,
            "product_ids_sha256": cache_meta.get("product_ids_sha256"),
        },
        "qdrant": {
            "collection_name": collection_name,
            "distance": "Cosine",
            "hnsw_m": settings.qdrant.hnsw_m,
            "hnsw_ef_construct": settings.qdrant.hnsw_ef_construct,
            "hnsw_full_scan_threshold": settings.qdrant.hnsw_full_scan_threshold,
            "indexing_threshold_kb": settings.qdrant.indexing_threshold_kb,
            "hnsw_search_ef": hnsw_ef,
            "payload_indexes": list(health.payload_index_fields),
            "points_count": health.points_count,
            "indexed_vectors_count": health.indexed_vectors_count,
        },
        "benchmark": {
            "faiss_num_threads": settings.embedding.faiss_num_threads,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
            "platform": platform.platform(),
        },
        "duplicates": {
            "status": "pending_calibration",
        },
    }
    save_json_artifact(final_config_payload, final_config_path)

    trace_path = save_experiment_trace(
        exp_id=f"qdrant_hnsw_ef{hnsw_ef}_{_slugify(model_name)}_{strategy}_full15k",
        config={
            **final_config_payload,
            "ann_fidelity": ann_fidelity.model_dump(),
            "filtered_checks": filtered_checks,
        },
        summary=dev_summary,
        outputs_dir=settings.paths.resolve_output("experiments").parent,
    )

    print("Evaluación integral en Qdrant completada:")
    print(f"  nDCG@10:              {dev_summary.ndcg_at_k:.4f}")
    print(f"  Recall@10:            {dev_summary.recall_at_k:.4f}")
    print(f"  MRR@10:               {dev_summary.mrr_at_k:.4f}")
    print(f"  Judged@10:            {dev_summary.judged_coverage_at_k:.4f}")
    print(
        f"  Recall@10_ANN:        {ann_fidelity.mean_recall_at_k_ann:.4f} "
        f"(mín: {ann_fidelity.min_recall_at_k_ann:.4f})"
    )
    print(
        f"  Latencia Qdrant p50/p95: {qdrant_latency.p50_ms:.4f} / {qdrant_latency.p95_ms:.4f} ms"
    )
    print(
        f"  Latencia FAISS  p50/p95: {oracle_latency.p50_ms:.4f} / {oracle_latency.p95_ms:.4f} ms"
    )
    print(f"  Filtros verificados:  {len(filtered_checks)}/4 (fugas={total_leaks})")
    print(f"  Métricas guardadas:   {metrics_path}")
    print(f"  Entrega ciega CSV:    {results_csv_path}")
    print(f"  Config congelada:     {final_config_path}")
    print(f"  Traza experimento:    {trace_path}")


if __name__ == "__main__":
    main()
