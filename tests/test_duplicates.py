"""Tests unitarios y de integración para control de altas y detección de duplicados."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_TOP_K, Settings, get_settings
from src.duplicates import (
    DuplicateDecisionRule,
    DuplicateDetector,
    DuplicateFeatures,
    DuplicatePrediction,
    check_brand_match,
    compare_candidates_with_oracle,
    compute_title_similarity,
    evaluate_duplicate_predictions,
    export_duplicate_results_csv,
    extract_duplicate_features,
    predict_from_features,
    sweep_vector_thresholds,
    update_final_config_duplicates,
)
from src.embeddings import EmbeddingModelContract, l2_normalize
from src.preprocessing import load_incoming_products
from src.qdrant_store import create_qdrant_client, get_collection_health
from src.search import QdrantSearcher, SearchResult


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


class _FakeEncoder:
    """Doble de prueba que verifica el uso exclusivo de encode_duplicates."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self._contract = EmbeddingModelContract(
            model_name="fake-encoder",
            embedding_dim=dim,
        )
        self.called_roles: list[str] = []
        self.last_texts: list[str] = []

    @property
    def model_name(self) -> str:
        return self._contract.model_name

    @property
    def contract(self) -> EmbeddingModelContract:
        return self._contract

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def effective_max_length(self) -> int:
        return 512

    def encode_queries(
        self,
        queries: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.called_roles.append("query")
        raise AssertionError("No debe usarse encode_queries en detección de duplicados.")

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.called_roles.append("document")
        raise AssertionError("Debe usarse encode_duplicates, no encode_documents.")

    def encode_duplicates(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.called_roles.append("duplicate")
        self.last_texts = list(texts)
        mat = np.ones((len(texts), self._dim), dtype=np.float32)
        return l2_normalize(mat)

    def metadata(self) -> dict[str, object]:
        return {"model_name": self.model_name}


class _FakeCandidateSearcher:
    """Doble de prueba para QdrantSearcher que registra parámetros de búsqueda."""

    def __init__(self, responses: list[list[SearchResult]]) -> None:
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    @property
    def collection_name(self) -> str:
        return "aurum_market_catalog"

    def search_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        brand_filter: str | None = None,
        active_only: bool = False,
        hnsw_ef: int | None = None,
    ) -> list[SearchResult]:
        idx = len(self.calls)
        self.calls.append(
            {
                "top_k": top_k,
                "brand_filter": brand_filter,
                "active_only": active_only,
                "hnsw_ef": hnsw_ef,
            }
        )
        return self._responses[idx]


# --- 1. Pruebas unitarias (sin Docker ni descarga de modelos) ---


def test_title_similarity_handles_reordering_accents_and_distributor_suffix() -> None:
    inc = "Interruptor Inteligente Wi-Fi MSS710 - distribuido por meross"
    cand = "MSS710 Interruptor Wi-Fi inteligente"
    assert compute_title_similarity(inc, cand) == pytest.approx(1.0)

    assert compute_title_similarity("Lámpara cálida", "Lampara calida") == pytest.approx(
        1.0
    )
    assert compute_title_similarity(None, "Producto") == 0.0
    assert compute_title_similarity("Producto", "   ") == 0.0


def test_brand_match_preserves_nan_and_handles_missing_values() -> None:
    assert check_brand_match("NAN", "NAN") is True
    assert check_brand_match("nike", "NIKE") is True
    assert check_brand_match("NAN", "NIKE") is False
    assert check_brand_match(None, "NIKE") is None
    assert check_brand_match("NIKE", "") is None


def test_extract_duplicate_features_edge_cases() -> None:
    empty_feat = extract_duplicate_features("INC-0", [], incoming_title="Algo")
    assert empty_feat.matched_product_id is None
    assert empty_feat.vector_score == 0.0
    assert empty_feat.score_margin == 0.0
    assert empty_feat.candidate_ids == []

    single = [
        SearchResult(
            product_id="P1",
            rank=1,
            title="Manta Polar",
            brand="Bedsure",
            score=0.92,
        )
    ]
    single_feat = extract_duplicate_features(
        "INC-1", single, incoming_title="Manta Polar", incoming_brand="Bedsure"
    )
    assert single_feat.matched_product_id == "P1"
    assert single_feat.second_product_id is None
    assert single_feat.score_margin == pytest.approx(0.92)
    assert single_feat.brand_match is True

    two = [
        SearchResult(
            product_id="P1",
            rank=1,
            title="Manta Polar",
            brand="Bedsure",
            score=0.92,
        ),
        SearchResult(
            product_id="P2",
            rank=2,
            title="Manta Sofa",
            brand="Bedsure",
            score=0.80,
        ),
    ]
    two_feat = extract_duplicate_features(
        "INC-2", two, incoming_title="Manta Polar", incoming_brand="Bedsure"
    )
    assert two_feat.second_product_id == "P2"
    assert two_feat.score_margin == pytest.approx(0.12)
    assert two_feat.candidate_ids == ["P1", "P2"]


def test_detector_uses_encode_duplicates_and_no_brand_filter() -> None:
    df = pd.DataFrame(
        [
            {
                "incoming_id": "INC-1",
                "title": "Producto A - distribuido por MarcaX",
                "brand": "MarcaX",
                "color": "Negro",
                "text": "<p>Producto A - distribuido por MarcaX</p>",
            }
        ]
    )
    encoder = _FakeEncoder()
    searcher = _FakeCandidateSearcher(
        responses=[
            [
                SearchResult(
                    product_id="P100",
                    rank=1,
                    title="Producto A",
                    brand="MarcaX",
                    score=0.93,
                ),
                SearchResult(
                    product_id="P200",
                    rank=2,
                    title="Producto B",
                    brand="Otra",
                    score=0.71,
                ),
            ]
        ]
    )
    detector = DuplicateDetector(searcher=searcher, encoder=encoder, strategy="clean_html")
    features = detector.inspect_dataframe(df, candidate_k=10, hnsw_ef=32)

    assert encoder.called_roles == ["duplicate"]
    assert encoder.last_texts == ["Producto A - distribuido por MarcaX"]
    assert searcher.calls == [
        {
            "top_k": 10,
            "brand_filter": None,
            "active_only": False,
            "hnsw_ef": 32,
        }
    ]
    assert len(features) == 1
    assert features[0].matched_product_id == "P100"
    assert features[0].title_similarity == pytest.approx(1.0)


def test_decision_rule_and_prediction_invariants() -> None:
    rule = DuplicateDecisionRule(
        vector_threshold=0.85,
        min_margin=0.05,
        min_title_similarity=0.40,
    )
    f_no_cand = DuplicateFeatures(incoming_id="A")
    f_low_vec = DuplicateFeatures(
        incoming_id="B",
        matched_product_id="P1",
        vector_score=0.80,
        score_margin=0.20,
        title_similarity=0.90,
    )
    f_low_margin = DuplicateFeatures(
        incoming_id="C",
        matched_product_id="P2",
        vector_score=0.90,
        score_margin=0.01,
        title_similarity=0.90,
    )
    f_low_title = DuplicateFeatures(
        incoming_id="D",
        matched_product_id="P3",
        vector_score=0.90,
        score_margin=0.10,
        title_similarity=0.20,
    )
    f_accept = DuplicateFeatures(
        incoming_id="E",
        matched_product_id="P4",
        vector_score=0.92,
        score_margin=0.15,
        title_similarity=0.85,
    )

    preds = predict_from_features(
        [f_no_cand, f_low_vec, f_low_margin, f_low_title, f_accept],
        rule,
    )
    assert [(p.incoming_id, p.predicted_duplicate, p.decision_reason) for p in preds] == [
        ("A", False, "no_candidates"),
        ("B", False, "below_vector_threshold"),
        ("C", False, "below_min_margin"),
        ("D", False, "below_min_title_similarity"),
        ("E", True, "accepted"),
    ]
    assert preds[-1].matched_product_id == "P4"
    assert all(p.matched_product_id is None for p in preds[:-1])

    with pytest.raises(ValueError, match="matched_product_id"):
        DuplicatePrediction(
            incoming_id="BAD-POS",
            predicted_duplicate=True,
            matched_product_id=None,
            score=0.95,
            decision_reason="accepted",
            features=f_accept,
        )

    with pytest.raises(ValueError, match="None"):
        DuplicatePrediction(
            incoming_id="BAD-NEG",
            predicted_duplicate=False,
            matched_product_id="P4",
            score=0.50,
            decision_reason="below_vector_threshold",
            features=f_low_vec,
        )


def test_evaluate_predictions_sweep_and_oracle_comparison() -> None:
    features = [
        DuplicateFeatures(
            incoming_id="D1",
            matched_product_id="REF-1",
            vector_score=0.95,
            score_margin=0.20,
            title_similarity=0.90,
            candidate_ids=["REF-1", "X1"],
        ),
        DuplicateFeatures(
            incoming_id="D2",
            matched_product_id="OTHER-2",
            vector_score=0.78,
            score_margin=0.05,
            title_similarity=0.50,
            candidate_ids=["OTHER-2", "REF-2"],
        ),
        DuplicateFeatures(
            incoming_id="N1",
            matched_product_id="X3",
            vector_score=0.82,
            score_margin=0.04,
            title_similarity=0.20,
            candidate_ids=["X3", "X4"],
        ),
        DuplicateFeatures(
            incoming_id="N2",
            matched_product_id="X5",
            vector_score=0.60,
            score_margin=0.02,
            title_similarity=0.10,
            candidate_ids=["X5", "X6"],
        ),
    ]
    gt_df = pd.DataFrame(
        [
            {"incoming_id": "D1", "is_duplicate": True, "reference_product_id": "REF-1"},
            {"incoming_id": "D2", "is_duplicate": True, "reference_product_id": "REF-2"},
            {"incoming_id": "N1", "is_duplicate": False, "reference_product_id": None},
            {"incoming_id": "N2", "is_duplicate": False, "reference_product_id": None},
        ]
    )

    preds = predict_from_features(features, DuplicateDecisionRule(vector_threshold=0.80))
    metrics = evaluate_duplicate_predictions(preds, gt_df)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1_score == pytest.approx(0.5)
    assert metrics.exact_reference_hits == 1
    assert metrics.top1_reference_hits == 1
    assert metrics.topk_reference_hits == 2

    sweep = sweep_vector_thresholds(features, gt_df, thresholds=[0.75, 0.85])
    assert len(sweep) == 2
    assert sweep[0].recall == pytest.approx(1.0)
    assert sweep[1].precision == pytest.approx(1.0)

    oracle_cmp = compare_candidates_with_oracle(
        features,
        exact_rankings={
            "D1": ["REF-1", "X1"],
            "D2": ["REF-2", "OTHER-2"],
            "N1": ["X3", "X4"],
            "N2": ["X5", "X6"],
        },
        k=2,
    )
    assert oracle_cmp.top1_exact_matches == 3
    assert oracle_cmp.top1_agreement_rate == pytest.approx(0.75)
    assert oracle_cmp.mean_recall_at_k_ann == pytest.approx(1.0)
    assert oracle_cmp.mismatched_incoming_ids == ["D2"]


def test_export_duplicate_results_csv_and_update_final_config(tmp_path: Path) -> None:
    f_pos = DuplicateFeatures(
        incoming_id="EVAL-1",
        matched_product_id="B001",
        vector_score=0.9123456,
    )
    f_neg = DuplicateFeatures(
        incoming_id="EVAL-2",
        matched_product_id="B002",
        vector_score=0.54321,
    )
    preds = [
        DuplicatePrediction(
            incoming_id="EVAL-1",
            predicted_duplicate=True,
            matched_product_id="B001",
            score=0.9123456,
            decision_reason="accepted",
            features=f_pos,
        ),
        DuplicatePrediction(
            incoming_id="EVAL-2",
            predicted_duplicate=False,
            matched_product_id=None,
            score=0.54321,
            decision_reason="below_vector_threshold",
            features=f_neg,
        ),
    ]

    csv_path = tmp_path / "resultados_duplicados.csv"
    export_duplicate_results_csv(
        preds, csv_path, ordered_incoming_ids=["EVAL-1", "EVAL-2"]
    )

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert list(rows[0].keys()) == [
        "incoming_id",
        "predicted_duplicate",
        "matched_product_id",
        "score",
    ]
    assert rows[0] == {
        "incoming_id": "EVAL-1",
        "predicted_duplicate": "true",
        "matched_product_id": "B001",
        "score": "0.912346",
    }
    assert rows[1] == {
        "incoming_id": "EVAL-2",
        "predicted_duplicate": "false",
        "matched_product_id": "",
        "score": "0.54321",
    }

    cfg_path = tmp_path / "final_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "embedding": {"model_name": "m"},
                "duplicates": {"status": "pending"},
            }
        ),
        encoding="utf-8",
    )
    update_final_config_duplicates(
        cfg_path,
        {"status": "calibrated", "rule": {"vector_threshold": 0.85}},
    )
    updated = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert updated["embedding"] == {"model_name": "m"}
    assert updated["duplicates"]["status"] == "calibrated"


# --- 2. Pruebas de integración contra Qdrant local y contrato de artefactos ---


def _is_unreachable_local_error(exc: BaseException) -> bool:
    """Identifica solo fallos de conexión local sin ocultar errores de auth o config."""
    current: BaseException | None = exc
    while current is not None:
        if isinstance(
            current,
            (ConnectionError, TimeoutError, httpx.ConnectError, httpx.ConnectTimeout),
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def test_qdrant_live_duplicate_candidate_retrieval(settings: Settings) -> None:
    client = create_qdrant_client(settings.qdrant)
    try:
        try:
            exists = client.collection_exists(settings.qdrant.collection_catalog)
        except Exception as exc:
            if _is_unreachable_local_error(exc):
                pytest.skip(f"Qdrant local no accesible: {exc}")
            raise

        assert exists, (
            f"La colección {settings.qdrant.collection_catalog!r} debe existir en Qdrant."
        )
        health = get_collection_health(client, settings.qdrant.collection_catalog)
        assert health.points_count == 15000
        assert health.indexed_vectors_count > 0
        assert health.is_green

        searcher = QdrantSearcher(
            client=client,
            collection_name=settings.qdrant.collection_catalog,
            config=settings.qdrant,
        )
        rng = np.random.default_rng(13)
        probe_vec = l2_normalize(rng.standard_normal((1, 768)).astype(np.float32))[0]
        candidates = searcher.search_vector(
            probe_vec,
            top_k=DEFAULT_TOP_K,
            brand_filter=None,
            active_only=False,
        )
        assert len(candidates) == DEFAULT_TOP_K
        features = extract_duplicate_features(
            "PROBE-001",
            candidates,
            incoming_title=candidates[0].title,
            incoming_brand=candidates[0].brand,
        )
        assert features.matched_product_id == candidates[0].product_id
        assert features.second_product_id == candidates[1].product_id
        assert features.score_margin >= 0.0
    finally:
        client.close()


def test_exported_duplicate_results_artifact_contract(settings: Settings) -> None:
    csv_path = settings.paths.resolve_output("resultados_duplicados.csv")
    eval_path = settings.paths.resolve_data("altas_evaluacion.csv")
    if not csv_path.exists():
        pytest.skip(
            "outputs/resultados_duplicados.csv aún no generado; "
            "ejecuta scripts/evaluate_duplicates.py."
        )

    eval_df = load_incoming_products(eval_path)
    expected_ids = eval_df["incoming_id"].tolist()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 14
    assert list(rows[0].keys()) == [
        "incoming_id",
        "predicted_duplicate",
        "matched_product_id",
        "score",
    ]
    assert [row["incoming_id"] for row in rows] == expected_ids

    for row in rows:
        assert row["predicted_duplicate"] in {"true", "false"}
        float(row["score"])
        if row["predicted_duplicate"] == "true":
            assert row["matched_product_id"].strip() != ""
        else:
            assert row["matched_product_id"] == ""
