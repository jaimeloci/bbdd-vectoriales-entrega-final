"""Generación reproducible y validación en FAISS Flat de los embeddings del catálogo."""

import argparse
import gc
import os
import platform
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Aislamos FAISS en mono-hilo sin fijar OMP_NUM_THREADS=1 globalmente
# para no frenar la inferencia de PyTorch en macOS Apple Silicon.
os.environ.setdefault("FAISS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false" if IS_APPLE_SILICON else "true")

import torch  # noqa: E402

from src.config import DEFAULT_TOP_K, get_settings  # noqa: E402
from src.embeddings import (  # noqa: E402
    SentenceTransformerEncoder,
    encode_catalog_dataframe,
    load_embedding_matrix,
    save_embedding_matrix,
)
from src.evaluate import evaluate_rankings, load_qrels, save_experiment_trace  # noqa: E402
from src.oracle_flat import FaissFlatOracle  # noqa: E402
from src.preprocessing import TextStrategy, load_catalog, load_csv_safe  # noqa: E402


def _slugify(value: str) -> str:
    return (
        value.lower()
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def _configure_cpu_threads(device: str, max_p_cores: int = 6) -> int:
    """Acota hilos en CPUs híbridas (no Apple Silicon) para evitar contención y throttling."""
    if device == "cpu" and not IS_APPLE_SILICON:
        threads = min(max_p_cores, os.cpu_count() or max_p_cores)
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera (o reutiliza desde caché) la matriz de embeddings del catálogo "
            "y valida su calidad sobre el oráculo exacto FAISS Flat."
        )
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Usa catalogo_muestra.csv (1.500 productos) en lugar del catálogo completo (15.000).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Sobrescribe EMBEDDING_MODEL definido en .env / src/config.py.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=("raw", "clean_html"),
        default="clean_html",
        help="Estrategia de preprocesamiento de texto (por defecto: clean_html).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Sobrescribe EMBEDDING_MAX_LENGTH definido en .env / src/config.py.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Sobrescribe EMBEDDING_BATCH_SIZE definido en .env / src/config.py.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula los embeddings aunque ya exista una caché válida en disco.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help=(
            "Omite la evaluación sobre consultas_desarrollo.csv "
            "tras generar y cachear los vectores."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    model_name = args.model or settings.embedding.model_name
    strategy: TextStrategy = args.strategy
    max_length = args.max_length if args.max_length is not None else settings.embedding.max_length
    batch_size = args.batch_size if args.batch_size is not None else settings.embedding.batch_size
    device = settings.embedding.device

    torch_threads = _configure_cpu_threads(device=device)

    catalog_filename = "catalogo_muestra.csv" if args.sample else "catalogo_productos.csv.gz"
    scope_tag = "sample1500" if args.sample else "full15k"

    len_tag = f"_len{max_length}" if max_length is not None else ""
    exp_id = f"dense_{_slugify(model_name)}_{strategy}{len_tag}_{scope_tag}"

    cache_dir = settings.paths.resolve_output("embeddings_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_prefix = cache_dir / exp_id

    catalog_df = load_catalog(settings.paths.resolve_data(catalog_filename))
    product_ids = catalog_df["product_id"].tolist()

    print(
        f"Configuración -> exp_id={exp_id} | catálogo={catalog_filename} ({len(catalog_df):,}) | "
        f"device={device} | threads={torch_threads} | "
        f"batch_size={batch_size} | max_length={max_length}"
    )

    encoder = SentenceTransformerEncoder(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        show_progress_bar=True,
    )

    npy_path = cache_prefix.with_suffix(".npy")
    meta_path = cache_prefix.with_suffix(".meta.json")

    try:
        if not args.force and npy_path.exists() and meta_path.exists():
            print(f"Cargando embeddings desde caché: {npy_path}")
            corpus_vecs, cache_meta = load_embedding_matrix(
                cache_prefix, expected_product_ids=product_ids
            )
            encode_seconds = float(cache_meta.get("extra", {}).get("encode_seconds", 0.0))
            loaded_from_cache = True
        else:
            print("Codificando catálogo...")
            t0 = time.perf_counter()
            corpus_vecs = encode_catalog_dataframe(encoder, catalog_df, strategy=strategy)
            encode_seconds = time.perf_counter() - t0
            save_embedding_matrix(
                corpus_vecs,
                product_ids,
                cache_prefix,
                metadata={
                    **encoder.metadata(),
                    "strategy": strategy,
                    "catalog": catalog_filename,
                    "encode_seconds": round(encode_seconds, 2),
                    "torch_num_threads": torch_threads,
                },
            )
            loaded_from_cache = False
            print(f"Matriz guardada en {npy_path} ({encode_seconds / 60:.2f} min)")

        encoder_meta = encoder.metadata()

        if args.skip_eval:
            return

        queries_df = load_csv_safe(settings.paths.resolve_data("consultas_desarrollo.csv"))
        qrels_by_query = load_qrels(settings.paths.resolve_data("relevancias_desarrollo.csv"))
        query_vecs = encoder.encode_queries(queries_df["query_text"].tolist())
    finally:
        del encoder
        gc.collect()

    oracle = FaissFlatOracle.from_catalog(
        corpus_vecs,
        catalog_df,
        num_threads=settings.embedding.faiss_num_threads,
    )

    matmul_report = oracle.verify_matmul_equivalence(query_vecs, top_k=DEFAULT_TOP_K)
    canary_report = oracle.verify_canary_self_retrieval(sample_size=20, seed=42)
    if not matmul_report.passed:
        raise AssertionError(f"Fallo de equivalencia matmul en {exp_id}: {matmul_report}")
    if not canary_report.passed:
        raise AssertionError(f"Fallo en queries canarias en {exp_id}: {canary_report}")

    latency = oracle.benchmark_latency(
        query_vecs,
        top_k=DEFAULT_TOP_K,
        warmup_runs=5,
        measured_runs=50,
    )

    rankings = oracle.search_batch(queries_df, query_vecs, top_k=DEFAULT_TOP_K)
    summary = evaluate_rankings(rankings, qrels_by_query, k=DEFAULT_TOP_K)

    exp_config: dict[str, object] = {
        **encoder_meta,
        "strategy": strategy,
        "catalog": catalog_filename,
        "catalog_size": len(catalog_df),
        "encode_seconds": round(encode_seconds, 2),
        "loaded_from_cache": loaded_from_cache,
        "torch_num_threads": torch_threads,
        "matmul_max_abs_diff": matmul_report.max_score_abs_diff,
        "canary_top1_hits": canary_report.top1_hits,
        "oracle_latency_p50_ms": round(latency.p50_ms, 4),
        "oracle_latency_p95_ms": round(latency.p95_ms, 4),
    }

    trace_path = save_experiment_trace(
        exp_id=exp_id,
        config=exp_config,
        summary=summary,
        outputs_dir=settings.paths.resolve_output("experiments").parent,
    )

    print("\nResultados sobre oráculo exacto FAISS Flat:")
    print(f"  nDCG@{DEFAULT_TOP_K}:    {summary.ndcg_at_k:.4f}")
    print(f"  Recall@{DEFAULT_TOP_K}:  {summary.recall_at_k:.4f}")
    print(f"  MRR@{DEFAULT_TOP_K}:     {summary.mrr_at_k:.4f}")
    print(f"  Judged@{DEFAULT_TOP_K}:  {summary.judged_coverage_at_k:.4f}")
    print(f"  Latencia p50/p95: {latency.p50_ms:.4f} / {latency.p95_ms:.4f} ms")
    print(f"  Traza guardada en: {trace_path}")


if __name__ == "__main__":
    main()
