"""Tests unitarios para fidelidad ANN y exportación de artefactos de evaluación."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluate import (
    ann_recall_at_k,
    evaluate_ann_fidelity,
    export_search_results_csv,
    save_json_artifact,
)
from src.search import SearchResult


def test_ann_recall_at_k_and_evaluate_ann_fidelity() -> None:
    assert ann_recall_at_k(["A", "B", "C"], ["A", "B", "D"], k=3) == pytest.approx(2 / 3)
    assert ann_recall_at_k(["A", "B"], ["A", "B"], k=2) == pytest.approx(1.0)

    summary = evaluate_ann_fidelity(
        ann_rankings={"Q1": ["A", "B", "C"], "Q2": ["X", "Y", "Z"]},
        exact_rankings={"Q1": ["A", "B", "D"], "Q2": ["X", "Y", "Z"]},
        k=3,
    )
    assert summary.num_queries == 2
    assert summary.mean_recall_at_k_ann == pytest.approx((2 / 3 + 1.0) / 2)
    assert summary.min_recall_at_k_ann == pytest.approx(2 / 3)
    assert summary.per_query[0].missed_ids == ["D"]
    assert summary.per_query[1].missed_ids == []


def test_export_search_results_csv_contract_and_validations(tmp_path: Path) -> None:
    eval_ids = [f"EVAL-{i}" for i in range(12)]
    results_by_eval = {
        eid: [
            SearchResult(
                product_id=f"{eid}-P{rank}",
                rank=rank,
                score=1.0 - rank * 0.05,
            )
            for rank in range(1, 11)
        ]
        for eid in eval_ids
    }

    csv_path = export_search_results_csv(
        results_by_eval,
        tmp_path / "resultados_busqueda.csv",
        ordered_eval_ids=eval_ids,
        top_k=10,
    )
    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["evaluation_id", "rank", "product_id", "score"]
    assert len(df) == 120
    assert df.groupby("evaluation_id")["product_id"].nunique().eq(10).all()
    assert df["rank"].min() == 1 and df["rank"].max() == 10

    # Rechaza duplicados dentro de la misma consulta
    bad_results = {
        "EVAL-0": [
            SearchResult(product_id="DUP", rank=1, score=0.9),
            SearchResult(product_id="DUP", rank=2, score=0.8),
        ]
    }
    with pytest.raises(ValueError, match="duplicado"):
        export_search_results_csv(bad_results, tmp_path / "bad.csv", top_k=2)


def test_save_json_artifact_writes_valid_utf8_json(tmp_path: Path) -> None:
    out = save_json_artifact({"ndcg_at_10": 0.5974, "latency_p50_ms": 3.12}, tmp_path / "m.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["ndcg_at_10"] == pytest.approx(0.5974)
    assert loaded["latency_p50_ms"] == pytest.approx(3.12)
