"""Tests unitarios para src/lexical.py y src/evaluate.py."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.evaluate import (
    dcg_at_k,
    evaluate_rankings,
    judged_coverage_at_k,
    load_qrels,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    save_experiment_trace,
)
from src.lexical import BM25Retriever, tokenize_spanish


@pytest.fixture
def sample_catalog_df() -> pd.DataFrame:
    """Catálogo mínimo sintético con marcas reales (incluida 'NAN') y HTML."""
    return pd.DataFrame(
        [
            {
                "product_id": "P1",
                "title": "Base tapizada 160x200 sin patas",
                "brand": "Pikolin",
                "color": "Gris",
                "text": "<p>Base tapizada transpirable 160x200 sin patas incluidas.</p>",
            },
            {
                "product_id": "P2",
                "title": "Colchón viscoelástico 160x200",
                "brand": "Pikolin",
                "color": "Blanco",
                "text": "Colchón ergonómico de espuma viscoelástica firmeza alta.",
            },
            {
                "product_id": "P3",
                "title": "Estantes de pared sin taladro para baño",
                "brand": "Acme",
                "color": "Negro",
                "text": "Estantería adhesiva resistente al agua, instalación sin taladro.",
            },
            {
                "product_id": "P4",
                "title": "Leche infantil ExpertPRO sin lactosa",
                "brand": "NAN",
                "color": None,
                "text": "Fórmula infantil sin lactosa para bebés.",
            },
        ]
    )


# ---------------------------------------------------------------------------
# Tests de src/lexical.py
# ---------------------------------------------------------------------------


def test_tokenize_spanish_normalizes_accents_and_preserves_negations() -> None:
    tokens = tokenize_spanish("Colchón 160x200 sin patas, ¡rápido!")
    assert tokens == ["colchon", "160x200", "sin", "patas", "rapido"]


def test_tokenize_spanish_handles_empty_and_none() -> None:
    assert tokenize_spanish(None) == []
    assert tokenize_spanish("") == []
    assert tokenize_spanish("   ---   ") == []


def test_bm25_retriever_ranks_expected_product_first(
    sample_catalog_df: pd.DataFrame,
) -> None:
    retriever = BM25Retriever.from_catalog(sample_catalog_df, strategy="clean_html")
    results = retriever.search("base tapizada 160x200 sin patas", top_k=3)

    assert len(results) == 3
    assert results[0].product_id == "P1"
    assert results[0].rank == 1
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].score >= results[1].score >= results[2].score


def test_bm25_retriever_brand_filter_exact_and_nan_brand(
    sample_catalog_df: pd.DataFrame,
) -> None:
    retriever = BM25Retriever.from_catalog(sample_catalog_df, strategy="clean_html")

    nan_results = retriever.search("leche sin lactosa", top_k=5, brand_filter="NAN")
    assert [r.product_id for r in nan_results] == ["P4"]
    assert all(r.brand == "NAN" for r in nan_results)

    pikolin_results = retriever.search("160x200", top_k=5, brand_filter="Pikolin")
    assert len(pikolin_results) == 2
    assert all(r.brand == "Pikolin" for r in pikolin_results)

    # Sensible a mayúsculas/minúsculas y marca inexistente -> vacío
    assert retriever.search("160x200", top_k=5, brand_filter="pikolin") == []
    assert retriever.search("160x200", top_k=5, brand_filter="Inexistente") == []


def test_bm25_retriever_empty_query_and_invalid_top_k(
    sample_catalog_df: pd.DataFrame,
) -> None:
    retriever = BM25Retriever.from_catalog(sample_catalog_df)
    assert retriever.search("   ", top_k=5) == []

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("colchon", top_k=0)


def test_bm25_retriever_validation_errors() -> None:
    with pytest.raises(ValueError, match="vacío"):
        BM25Retriever([], [], [], [], [])

    with pytest.raises(ValueError, match="longitud"):
        BM25Retriever(["P1", "P2"], ["t1", "t2"], [None, None], [None, None], [["a"]])


def test_bm25_retriever_search_batch(sample_catalog_df: pd.DataFrame) -> None:
    retriever = BM25Retriever.from_catalog(sample_catalog_df)
    queries_df = pd.DataFrame(
        [
            {"query_id": "Q1", "query_text": "estantes sin taladro"},
            {"query_id": "Q2", "query_text": "leche sin lactosa"},
        ]
    )
    batch = retriever.search_batch(queries_df, top_k=2)

    assert set(batch.keys()) == {"Q1", "Q2"}
    assert batch["Q1"][0].product_id == "P3"
    assert batch["Q2"][0].product_id == "P4"


# ---------------------------------------------------------------------------
# Tests de src/evaluate.py
# ---------------------------------------------------------------------------


def test_dcg_and_ndcg_exact_esci_gain_formula() -> None:
    # Contrato fijo: E=3 (2^3-1=7), S=2 (2^2-1=3), C=1 (2^1-1=1), I=0 (0)
    qrels = {"P1": "E", "P2": "S", "P3": "C", "P4": "I"}

    # Ranking perfecto -> nDCG = 1.0
    assert ndcg_at_k(["P1", "P2", "P3", "P4"], qrels, k=4) == pytest.approx(1.0)

    # Ranking subóptimo con producto no juzgado ("P99" -> ganancia 0)
    retrieved = ["P2", "P99", "P1"]
    expected_dcg = (
        (2**2 - 1) / math.log2(2)
        + 0.0 / math.log2(3)
        + (2**3 - 1) / math.log2(4)
    )
    expected_idcg = (
        (2**3 - 1) / math.log2(2)
        + (2**2 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    )
    assert dcg_at_k([2.0, 0.0, 3.0], k=3) == pytest.approx(expected_dcg)
    assert ndcg_at_k(retrieved, qrels, k=3) == pytest.approx(
        expected_dcg / expected_idcg
    )


def test_ndcg_returns_zero_when_all_qrels_are_irrelevant() -> None:
    qrels = {"P1": "I", "P2": "I"}
    assert ndcg_at_k(["P1", "P2"], qrels, k=2) == 0.0


def test_recall_and_mrr_use_binary_policy_e_and_s_only() -> None:
    qrels = {"P1": "E", "P2": "S", "P3": "C", "P4": "I"}

    # P3 (C) y P4 (I) no son relevantes en la política binaria {E, S}
    assert recall_at_k(["P3", "P4", "P2"], qrels, k=3) == pytest.approx(0.5)
    assert mrr_at_k(["P3", "P4", "P2"], qrels, k=3) == pytest.approx(1.0 / 3.0)

    # Sin ningún relevante {E, S} en el ranking
    assert recall_at_k(["P3", "P4", "P99"], qrels, k=3) == 0.0
    assert mrr_at_k(["P3", "P4", "P99"], qrels, k=3) == 0.0

    # Sin relevantes en qrels
    assert recall_at_k(["P3"], {"P3": "C", "P4": "I"}, k=2) == 0.0


def test_judged_coverage_at_k_distinguishes_judged_from_unjudged() -> None:
    qrels = {"P1": "E", "P2": "I"}
    # 2 juzgados (P1 y P2, aunque P2 sea I) sobre k=4 -> 0.5
    assert judged_coverage_at_k(["P1", "P99", "P2", "P100"], qrels, k=4) == pytest.approx(
        0.5
    )


def test_duplicate_product_ids_in_ranking_raises_value_error() -> None:
    qrels = {"P1": "E", "P2": "S"}
    with pytest.raises(ValueError, match="duplicados"):
        ndcg_at_k(["P1", "P1", "P2"], qrels, k=3)
    with pytest.raises(ValueError, match="duplicados"):
        recall_at_k(["P1", "P1"], qrels, k=2)
    with pytest.raises(ValueError, match="duplicados"):
        mrr_at_k(["P1", "P1"], qrels, k=2)


def test_evaluate_rankings_macro_average_and_unjudged_labels() -> None:
    qrels_by_query = {
        "Q1": {"P1": "E", "P2": "S"},
        "Q2": {"P3": "E"},
    }
    rankings = {
        "Q1": ["P1", "P99"],  # nDCG < 1, Recall=0.5, MRR=1.0, cov=0.5
        "Q2": ["P3", "P88"],  # nDCG=1.0, Recall=1.0, MRR=1.0, cov=0.5
    }
    summary = evaluate_rankings(rankings, qrels_by_query, k=2)

    assert summary.k == 2
    assert summary.num_queries == 2
    assert summary.recall_at_k == pytest.approx(0.75)
    assert summary.mrr_at_k == pytest.approx(1.0)
    assert summary.judged_coverage_at_k == pytest.approx(0.5)
    assert summary.per_query[0].query_id == "Q1"
    assert summary.per_query[0].retrieved_labels == ["E", None]
    assert summary.per_query[1].query_id == "Q2"
    assert summary.per_query[1].retrieved_labels == ["E", None]


def test_evaluate_rankings_empty_qrels_raises() -> None:
    with pytest.raises(ValueError, match="vacío"):
        evaluate_rankings({}, {})


def test_load_qrels_valid_and_invalid(tmp_path: Path) -> None:
    valid_csv = tmp_path / "qrels.csv"
    valid_csv.write_text(
        "query_id,product_id,esci_label,relevance\n"
        "Q1,P1,E,3\n"
        "Q1,P2,S,2\n"
        "Q2,P3,I,0\n",
        encoding="utf-8",
    )
    qrels = load_qrels(valid_csv)
    assert qrels == {"Q1": {"P1": "E", "P2": "S"}, "Q2": {"P3": "I"}}

    bad_label_csv = tmp_path / "bad_qrels.csv"
    bad_label_csv.write_text(
        "query_id,product_id,esci_label\nQ1,P1,X\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Etiqueta ESCI inválida"):
        load_qrels(bad_label_csv)


def test_save_experiment_trace_writes_expected_json(tmp_path: Path) -> None:
    qrels_by_query = {"Q1": {"P1": "E", "P2": "S"}}
    summary = evaluate_rankings({"Q1": ["P1", "P2"]}, qrels_by_query, k=2)

    output_path = save_experiment_trace(
        exp_id="bm25_clean_html_test",
        config={"retriever": "BM25Okapi", "strategy": "clean_html", "k1": 1.5, "b": 0.75},
        summary=summary,
        outputs_dir=tmp_path,
    )

    assert output_path == tmp_path / "experiments" / "bm25_clean_html_test.json"
    assert output_path.exists()

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["exp_id"] == "bm25_clean_html_test"
    assert payload["config"]["strategy"] == "clean_html"
    assert payload["metrics"]["ndcg_at_2"] == pytest.approx(1.0)
    assert payload["metrics"]["recall_at_2"] == pytest.approx(1.0)
    assert payload["metrics"]["mrr_at_2"] == pytest.approx(1.0)
    assert payload["metrics"]["judged_coverage_at_2"] == pytest.approx(1.0)
    assert len(payload["per_query"]) == 1
    assert payload["per_query"][0]["retrieved_ids"] == ["P1", "P2"]
