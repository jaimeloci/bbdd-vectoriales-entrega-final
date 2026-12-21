"""Métricas de evaluación ESCI y trazabilidad de experimentos para Aurum Market."""

import json
import math
import csv
import time
import numpy as np
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.config import (
    DEFAULT_TOP_K,
    ESCI_GAIN_MAP,
    RELEVANT_ESCI_LABELS,
    get_settings,
)
from src.preprocessing import load_csv_safe


class QueryEvaluation(BaseModel):
    """Métricas detalladas y ranking recuperado para una consulta individual."""

    query_id: str
    ndcg_at_k: float
    recall_at_k: float
    mrr_at_k: float
    judged_coverage_at_k: float
    retrieved_ids: list[str]
    retrieved_labels: list[str | None]


class EvaluationSummary(BaseModel):
    """Resumen macro-promediado sobre el conjunto de consultas evaluadas."""

    k: int
    num_queries: int
    ndcg_at_k: float
    recall_at_k: float
    mrr_at_k: float
    judged_coverage_at_k: float
    per_query: list[QueryEvaluation]


class ExperimentTrace(BaseModel):
    """Registro persistente de un experimento en outputs/experiments/<exp_id>.json."""

    exp_id: str
    timestamp_utc: str
    config: dict[str, Any]
    metrics: dict[str, float]
    per_query: list[QueryEvaluation]


def load_qrels(path: Path) -> dict[str, dict[str, str]]:
    """Carga relevancias_desarrollo.csv como {query_id: {product_id: esci_label}}."""
    df = load_csv_safe(path)
    required_cols = {"query_id", "product_id", "esci_label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en qrels: {sorted(missing)}")

    qrels: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        qid = row["query_id"]
        pid = row["product_id"]
        label = row["esci_label"]
        if label not in ESCI_GAIN_MAP:
            raise ValueError(
                f"Etiqueta ESCI inválida '{label}' para query_id={qid}, product_id={pid}."
            )
        qrels.setdefault(qid, {})[pid] = label
    return qrels


def _validate_unique_ranking(retrieved_ids: Sequence[str], k: int) -> list[str]:
    """Recorta a top-k y valida que no existan product_id duplicados."""
    if k <= 0:
        raise ValueError("k debe ser un entero positivo.")
    top_ids = list(retrieved_ids[:k])
    if len(set(top_ids)) != len(top_ids):
        raise ValueError("El ranking contiene product_id duplicados dentro del Top-K.")
    return top_ids


def dcg_at_k(gains: Sequence[float], k: int = DEFAULT_TOP_K) -> float:
    """Calcula DCG@k con ganancia exponencial estándar: (2^g - 1) / log2(rank + 1)."""
    return sum(
        (2.0**gain - 1.0) / math.log2(rank + 1)
        for rank, gain in enumerate(gains[:k], start=1)
    )


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, str],
    k: int = DEFAULT_TOP_K,
) -> float:
    """Calcula nDCG@k usando ESCI_GAIN_MAP (E=3, S=2, C=1, I=0; no juzgado=0)."""
    top_ids = _validate_unique_ranking(retrieved_ids, k)
    gains = [
        float(ESCI_GAIN_MAP[qrels[pid]]) if pid in qrels else 0.0
        for pid in top_ids
    ]
    ideal_gains = sorted(
        (float(ESCI_GAIN_MAP[label]) for label in qrels.values()),
        reverse=True,
    )
    idcg = dcg_at_k(ideal_gains, k=k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(gains, k=k) / idcg


def recall_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, str],
    k: int = DEFAULT_TOP_K,
) -> float:
    """Calcula Recall@k con política binaria fija: relevantes = {E, S}."""
    top_ids = _validate_unique_ranking(retrieved_ids, k)
    relevant_ids = {
        pid for pid, label in qrels.items() if label in RELEVANT_ESCI_LABELS
    }
    if not relevant_ids:
        return 0.0
    hits = sum(1 for pid in top_ids if pid in relevant_ids)
    return hits / len(relevant_ids)


def mrr_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, str],
    k: int = DEFAULT_TOP_K,
) -> float:
    """Calcula MRR@k con política binaria fija: relevantes = {E, S}."""
    top_ids = _validate_unique_ranking(retrieved_ids, k)
    for rank, pid in enumerate(top_ids, start=1):
        if qrels.get(pid) in RELEVANT_ESCI_LABELS:
            return 1.0 / rank
    return 0.0


def judged_coverage_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, str],
    k: int = DEFAULT_TOP_K,
) -> float:
    """Fracción de posiciones en el Top-K que cuentan con juicio ESCI en qrels."""
    top_ids = _validate_unique_ranking(retrieved_ids, k)
    judged_count = sum(1 for pid in top_ids if pid in qrels)
    return judged_count / k


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels_by_query: Mapping[str, Mapping[str, str]],
    *,
    k: int = DEFAULT_TOP_K,
) -> EvaluationSummary:
    """Evalúa un diccionario {query_id: [product_id, ...]} contra los qrels."""
    if not qrels_by_query:
        raise ValueError("qrels_by_query no puede estar vacío.")

    per_query: list[QueryEvaluation] = []
    for query_id in sorted(qrels_by_query):
        qrels = qrels_by_query[query_id]
        retrieved = list(rankings.get(query_id, []))[:k]
        per_query.append(
            QueryEvaluation(
                query_id=query_id,
                ndcg_at_k=ndcg_at_k(retrieved, qrels, k=k),
                recall_at_k=recall_at_k(retrieved, qrels, k=k),
                mrr_at_k=mrr_at_k(retrieved, qrels, k=k),
                judged_coverage_at_k=judged_coverage_at_k(retrieved, qrels, k=k),
                retrieved_ids=retrieved,
                retrieved_labels=[qrels.get(pid) for pid in retrieved],
            )
        )

    n = len(per_query)
    return EvaluationSummary(
        k=k,
        num_queries=n,
        ndcg_at_k=sum(q.ndcg_at_k for q in per_query) / n,
        recall_at_k=sum(q.recall_at_k for q in per_query) / n,
        mrr_at_k=sum(q.mrr_at_k for q in per_query) / n,
        judged_coverage_at_k=sum(q.judged_coverage_at_k for q in per_query) / n,
        per_query=per_query,
    )


def save_experiment_trace(
    exp_id: str,
    config: Mapping[str, Any],
    summary: EvaluationSummary,
    *,
    outputs_dir: Path | None = None,
) -> Path:
    """Persiste configuración, métricas e IDs recuperados en outputs/experiments/<exp_id>.json."""
    base_outputs = outputs_dir or get_settings().paths.outputs_dir
    experiments_dir = base_outputs / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    trace = ExperimentTrace(
        exp_id=exp_id,
        timestamp_utc=datetime.now(UTC).isoformat(),
        config=dict(config),
        metrics={
            f"ndcg_at_{summary.k}": round(summary.ndcg_at_k, 6),
            f"recall_at_{summary.k}": round(summary.recall_at_k, 6),
            f"mrr_at_{summary.k}": round(summary.mrr_at_k, 6),
            f"judged_coverage_at_{summary.k}": round(summary.judged_coverage_at_k, 6),
        },
        per_query=summary.per_query,
    )

    output_path = experiments_dir / f"{exp_id}.json"
    output_path.write_text(
        json.dumps(trace.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


class QueryAnnFidelity(BaseModel):
    """Fidelidad Recall@k_ANN para una consulta individual frente al oráculo exacto."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    recall_at_k_ann: float
    exact_ids: list[str]
    ann_ids: list[str]
    missed_ids: list[str]


class AnnFidelitySummary(BaseModel):
    """Resumen agregado de fidelidad ANN (Qdrant HNSW vs. FAISS Flat)."""

    model_config = ConfigDict(frozen=True)

    k: int
    num_queries: int
    mean_recall_at_k_ann: float
    min_recall_at_k_ann: float
    per_query: list[QueryAnnFidelity]


class QdrantLatencyBenchmark(BaseModel):
    """Estadísticos de latencia por consulta en Qdrant en régimen estacionario."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    num_queries: int
    top_k: int
    hnsw_ef: int | None
    warmup_runs: int
    measured_runs: int
    p50_ms: float
    p95_ms: float
    mean_ms: float


def ann_recall_at_k(
    ann_ids: Sequence[str],
    exact_ids: Sequence[str],
    *,
    k: int = DEFAULT_TOP_K,
) -> float:
    """Calcula Recall@k_ANN comparando el Top-K aproximado frente al Top-K exacto."""
    top_ann = _validate_unique_ranking(ann_ids, k)
    top_exact = _validate_unique_ranking(exact_ids, k)
    if not top_exact:
        return 0.0
    hits = len(set(top_ann).intersection(top_exact))
    return hits / len(top_exact)


def evaluate_ann_fidelity(
    ann_rankings: Mapping[str, Sequence[str]],
    exact_rankings: Mapping[str, Sequence[str]],
    *,
    k: int = DEFAULT_TOP_K,
) -> AnnFidelitySummary:
    """Evalúa Recall@k_ANN para todas las consultas frente al oráculo exacto."""
    if not exact_rankings:
        raise ValueError("exact_rankings no puede estar vacío.")

    per_query: list[QueryAnnFidelity] = []
    for query_id in sorted(exact_rankings):
        exact_top = _validate_unique_ranking(exact_rankings[query_id], k)
        ann_top = _validate_unique_ranking(ann_rankings.get(query_id, []), k)
        ann_set = set(ann_top)
        missed = [pid for pid in exact_top if pid not in ann_set]
        rec = ann_recall_at_k(ann_top, exact_top, k=k)
        per_query.append(
            QueryAnnFidelity(
                query_id=query_id,
                recall_at_k_ann=rec,
                exact_ids=exact_top,
                ann_ids=ann_top,
                missed_ids=missed,
            )
        )

    recalls = [item.recall_at_k_ann for item in per_query]
    return AnnFidelitySummary(
        k=k,
        num_queries=len(per_query),
        mean_recall_at_k_ann=sum(recalls) / len(recalls),
        min_recall_at_k_ann=min(recalls),
        per_query=per_query,
    )


def benchmark_qdrant_latency(
    searcher: Any,
    query_vectors: np.ndarray,
    *,
    top_k: int = DEFAULT_TOP_K,
    warmup_runs: int = 5,
    measured_runs: int = 50,
    hnsw_ef: int | None = None,
) -> QdrantLatencyBenchmark:
    """Mide latencia p50/p95 por consulta en Qdrant tras warmup."""
    if top_k <= 0:
        raise ValueError("top_k debe ser mayor que 0.")
    if warmup_runs < 0 or measured_runs <= 0:
        raise ValueError("warmup_runs debe ser >= 0 y measured_runs > 0.")

    q_mat = np.asarray(query_vectors, dtype=np.float32)
    if q_mat.ndim != 2 or q_mat.shape[0] == 0:
        raise ValueError("Se requiere una matriz 2D no vacía de vectores de consulta.")

    for _ in range(warmup_runs):
        for idx in range(q_mat.shape[0]):
            searcher.search_vector(q_mat[idx], top_k=top_k, hnsw_ef=hnsw_ef)

    timings_ms: list[float] = []
    for _ in range(measured_runs):
        for idx in range(q_mat.shape[0]):
            t0 = time.perf_counter()
            searcher.search_vector(q_mat[idx], top_k=top_k, hnsw_ef=hnsw_ef)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return QdrantLatencyBenchmark(
        collection_name=str(searcher.collection_name),
        num_queries=int(q_mat.shape[0]),
        top_k=top_k,
        hnsw_ef=hnsw_ef,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        mean_ms=float(np.mean(arr)),
    )


def export_search_results_csv(
    results_by_eval_id: Mapping[str, Sequence[Any]],
    output_path: Path,
    *,
    ordered_eval_ids: Sequence[str] | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> Path:
    """Exporta outputs/resultados_busqueda.csv validando unicidad y esquema oficial."""
    eval_ids = list(ordered_eval_ids) if ordered_eval_ids is not None else sorted(
        results_by_eval_id.keys()
    )
    if not eval_ids:
        raise ValueError("No hay evaluation_id para exportar.")

    rows: list[dict[str, object]] = []
    for eval_id in eval_ids:
        hits = list(results_by_eval_id.get(eval_id, []))[:top_k]
        if len(hits) != top_k:
            raise ValueError(
                f"La consulta {eval_id!r} devolvió {len(hits)} resultados (se esperaban {top_k})."
            )
        seen_ids: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            pid = str(hit.product_id)
            if pid in seen_ids:
                raise ValueError(f"product_id duplicado {pid!r} en {eval_id!r}.")
            seen_ids.add(pid)
            rows.append(
                {
                    "evaluation_id": str(eval_id),
                    "rank": rank,
                    "product_id": pid,
                    "score": round(float(hit.score), 6),
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["evaluation_id", "rank", "product_id", "score"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def save_json_artifact(payload: Mapping[str, Any], output_path: Path) -> Path:
    """Persiste un artefacto JSON determinista con codificación UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dict(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path
