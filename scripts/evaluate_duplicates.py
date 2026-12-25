"""Evaluación de control de altas duplicadas y exportación de artefactos."""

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
from src.duplicates import (  # noqa: E402
    DEFAULT_DUPLICATE_VECTOR_THRESHOLD,
    DuplicateDecisionRule,
    DuplicateDetector,
    evaluate_duplicate_predictions,
    export_duplicate_results_csv,
    predict_from_features,
    update_final_config_duplicates,
)
from src.embeddings import SentenceTransformerEncoder  # noqa: E402
from src.evaluate import save_json_artifact  # noqa: E402
from src.preprocessing import TextStrategy, load_incoming_products  # noqa: E402
from src.qdrant_store import create_qdrant_client, get_collection_health  # noqa: E402
from src.search import QdrantSearcher  # noqa: E402


def _slugify(value: str) -> str:
    return value.lower().replace("/", "_").replace("-", "_").replace(".", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa la regla calibrada de detección de duplicados sobre Qdrant, "
            "exporta resultados_duplicados.csv y actualiza final_config.json."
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
        help="Estrategia de texto aplicada a las fichas entrantes.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Número de vecinos recuperados por ficha entrante (por defecto: 10).",
    )
    parser.add_argument(
        "--hnsw-ef",
        type=int,
        default=None,
        help="Sobrescribe HNSW_SEARCH_EF para las consultas en Qdrant.",
    )
    parser.add_argument(
        "--vector-threshold",
        type=float,
        default=DEFAULT_DUPLICATE_VECTOR_THRESHOLD,
        help="Umbral mínimo de similitud coseno Top-1 para marcar duplicado.",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.0,
        help="Margen mínimo Top-1 vs. Top-2 (0.0 lo desactiva).",
    )
    parser.add_argument(
        "--min-title-sim",
        type=float,
        default=0.0,
        help="Similitud léxica mínima de título normalizado (0.0 la desactiva).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()

    collection_name = args.collection or settings.qdrant.collection_catalog
    strategy: TextStrategy = args.strategy
    hnsw_ef = args.hnsw_ef if args.hnsw_ef is not None else settings.qdrant.hnsw_search_ef

    rule = DuplicateDecisionRule(
        vector_threshold=args.vector_threshold,
        min_margin=args.min_margin,
        min_title_similarity=args.min_title_sim,
        candidate_k=args.candidate_k,
        text_strategy=strategy,
    )

    dev_df = load_incoming_products(settings.paths.resolve_data("altas_desarrollo.csv"))
    eval_df = load_incoming_products(settings.paths.resolve_data("altas_evaluacion.csv"))

    encoder = SentenceTransformerEncoder(
        model_name=settings.embedding.model_name,
        device=settings.embedding.device,
        batch_size=settings.embedding.batch_size,
        max_length=settings.embedding.max_length,
        show_progress_bar=False,
    )

    client = create_qdrant_client(settings.qdrant)
    try:
        health = get_collection_health(client, collection_name)
        if health.points_count != 15000:
            raise RuntimeError(
                f"La colección {collection_name!r} tiene {health.points_count} puntos "
                "(se esperaban 15000 en el catálogo base limpio)."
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
        detector = DuplicateDetector(
            searcher=searcher,
            encoder=encoder,
            strategy=strategy,
        )

        try:
            dev_vecs = detector.encode_incoming(dev_df)
            eval_vecs = detector.encode_incoming(eval_df)
        finally:
            del encoder
            gc.collect()

        dev_features = detector.inspect_dataframe(
            dev_df,
            candidate_k=rule.candidate_k,
            hnsw_ef=hnsw_ef,
            vectors=dev_vecs,
        )
        dev_predictions = predict_from_features(dev_features, rule)
        dev_metrics = evaluate_duplicate_predictions(dev_predictions, dev_df)

        eval_features = detector.inspect_dataframe(
            eval_df,
            candidate_k=rule.candidate_k,
            hnsw_ef=hnsw_ef,
            vectors=eval_vecs,
        )
        eval_predictions = predict_from_features(eval_features, rule)
    finally:
        client.close()

    results_csv_path = settings.paths.resolve_output("resultados_duplicados.csv")
    export_duplicate_results_csv(
        eval_predictions,
        results_csv_path,
        ordered_incoming_ids=eval_df["incoming_id"].tolist(),
    )

    eval_pos_count = sum(1 for pred in eval_predictions if pred.predicted_duplicate)
    eval_neg_count = len(eval_predictions) - eval_pos_count

    duplicates_config_block: dict[str, Any] = {
        "status": "calibrated",
        "collection_name": collection_name,
        "encoding_role": "duplicate",
        "text_strategy": strategy,
        "candidate_k": rule.candidate_k,
        "hnsw_search_ef": hnsw_ef,
        "rule": {
            "vector_threshold": rule.vector_threshold,
            "min_margin": rule.min_margin,
            "min_title_similarity": rule.min_title_similarity,
        },
        "dev_metrics": {
            "total": dev_metrics.total,
            "true_positives": dev_metrics.true_positives,
            "false_positives": dev_metrics.false_positives,
            "true_negatives": dev_metrics.true_negatives,
            "false_negatives": dev_metrics.false_negatives,
            "precision": round(dev_metrics.precision, 6),
            "recall": round(dev_metrics.recall, 6),
            "f1_score": round(dev_metrics.f1_score, 6),
            "exact_reference_hits": dev_metrics.exact_reference_hits,
            "exact_reference_recall": round(dev_metrics.exact_reference_recall, 6),
            "top1_reference_hits": dev_metrics.top1_reference_hits,
            "topk_reference_hits": dev_metrics.topk_reference_hits,
        },
        "eval_summary": {
            "total": len(eval_predictions),
            "predicted_duplicates": eval_pos_count,
            "predicted_non_duplicates": eval_neg_count,
        },
    }

    final_config_path = settings.paths.resolve_output("final_config.json")
    update_final_config_duplicates(final_config_path, duplicates_config_block)

    model_slug = _slugify(settings.embedding.model_name)
    trace_path = (
        settings.paths.resolve_output("experiments")
        / f"duplicates_qdrant_ef{hnsw_ef}_{model_slug}_{strategy}.json"
    )
    trace_payload: dict[str, Any] = {
        "duplicates_config": duplicates_config_block,
        "dev_predictions": [pred.model_dump() for pred in dev_predictions],
        "eval_predictions": [
            {
                "incoming_id": pred.incoming_id,
                "predicted_duplicate": pred.predicted_duplicate,
                "matched_product_id": pred.matched_product_id,
                "score": round(pred.score, 6),
                "decision_reason": pred.decision_reason,
            }
            for pred in eval_predictions
        ],
    }
    save_json_artifact(trace_payload, trace_path)

    print("Evaluación de control de duplicados completada:")
    print(
        f"  Regla activa:         vector_threshold={rule.vector_threshold:.2f}, "
        f"min_margin={rule.min_margin:.2f}, min_title_sim={rule.min_title_similarity:.2f}"
    )
    print(
        f"  Desarrollo (n={dev_metrics.total}):   "
        f"TP={dev_metrics.true_positives} FP={dev_metrics.false_positives} "
        f"TN={dev_metrics.true_negatives} FN={dev_metrics.false_negatives}"
    )
    print(
        f"  Métricas desarrollo:  Precision={dev_metrics.precision:.4f} | "
        f"Recall={dev_metrics.recall:.4f} | F1-Score={dev_metrics.f1_score:.4f}"
    )
    print(
        f"  Referencia exacta:    Top-1={dev_metrics.top1_reference_hits}/"
        f"{dev_metrics.total_positives} | "
        f"Acertados en positivos={dev_metrics.exact_reference_hits}/"
        f"{dev_metrics.total_positives}"
    )
    print(
        f"  Evaluación (n={len(eval_predictions)}):   "
        f"{eval_pos_count} duplicados, {eval_neg_count} no duplicados"
    )
    print(f"  Entrega ciega CSV:    {results_csv_path}")
    print(f"  Config actualizada:   {final_config_path}")
    print(f"  Traza experimento:    {trace_path}")


if __name__ == "__main__":
    main()
