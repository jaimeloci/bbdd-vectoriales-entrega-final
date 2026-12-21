"""Tests unitarios de representación vectorial y oráculo exacto FAISS Flat."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import get_settings
from src.embeddings import (
    SentenceTransformerEncoder,
    encode_catalog_dataframe,
    get_model_contract,
    l2_normalize,
    load_embedding_matrix,
    save_embedding_matrix,
    validate_unit_vectors,
)
from src.evaluate import evaluate_rankings
from src.oracle_flat import FaissFlatOracle


class _StubSentenceTransformer:
    """Backend determinista en memoria que evita descargas de Hugging Face."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.max_seq_length = 0
        self.recorded_inputs: list[str] = []
        self.recorded_batch_sizes: list[int] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
    ) -> np.ndarray:
        self.recorded_inputs.extend(sentences)
        self.recorded_batch_sizes.append(batch_size)
        rows = []
        for text in sentences:
            seed = abs(hash(text)) % (2**31)
            rng = np.random.default_rng(seed)
            # Vector sin normalizar deliberadamente para validar la normalización del encoder.
            vec = rng.uniform(0.5, 5.0, size=self.dim).astype(np.float32)
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


def test_embedding_config_device_defaults_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING_DEVICE", raising=False)
    monkeypatch.delenv("EMBEDDING_MAX_LENGTH", raising=False)
    settings = get_settings()
    assert settings.embedding.device == "cpu"
    assert settings.embedding.max_length == 512

    monkeypatch.setenv("EMBEDDING_MAX_LENGTH", "")
    assert get_settings().embedding.max_length is None


def test_model_contracts_formatting_asymmetric_and_symmetric() -> None:
    e5 = get_model_contract("intfloat/multilingual-e5-small")
    assert e5.format_query("funda ipad") == "query: funda ipad"
    assert e5.format_document("Funda protectora") == "passage: Funda protectora"
    assert e5.format_duplicate("Funda protectora") == "passage: Funda protectora"
    assert e5.recommended_max_length == 512

    snowflake = get_model_contract("Snowflake/snowflake-arctic-embed-m-v2.0")
    assert snowflake.format_query("lentejas sin gluten") == "query: lentejas sin gluten"
    assert snowflake.format_document("Lentejas ecológicas") == "Lentejas ecológicas"
    assert snowflake.format_duplicate("Lentejas ecológicas") == "Lentejas ecológicas"
    assert snowflake.recommended_max_length == 512
    assert snowflake.native_max_length == 8192


def test_l2_normalize_mrl_and_zero_vector_guard() -> None:
    raw = np.array([[3.0, 4.0, 0.0, 0.0], [1.0, 2.0, 2.0, 4.0]], dtype=np.float64)
    # Pasa un slice no contiguo en memoria para verificar la conversión contigua.
    non_contiguous = raw.T[:, ::-1].T
    unit = l2_normalize(non_contiguous)
    assert validate_unit_vectors(unit)
    assert unit.shape == (2, 4)

    truncated = l2_normalize(raw, truncate_dim=2)
    assert truncated.shape == (2, 2)
    assert validate_unit_vectors(truncated)
    assert np.allclose(truncated[0], [0.6, 0.8], atol=1e-5)

    with pytest.raises(ValueError, match="norma cero"):
        l2_normalize(np.zeros((1, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="NaN"):
        l2_normalize(np.array([[1.0, np.nan]], dtype=np.float32))


def test_encoder_batching_mrl_and_empty_inputs() -> None:
    stub = _StubSentenceTransformer(dim=16)
    encoder = SentenceTransformerEncoder(
        "Snowflake/snowflake-arctic-embed-m-v2.0",
        device="cpu",
        batch_size=16,
        max_length=512,
        truncate_dim=8,
        model=stub,
    )
    assert stub.max_seq_length == 512
    assert encoder.embedding_dim == 8

    q_vecs = encoder.encode_queries(["funda ipad air 4 sin tapa", "base tapizada"])
    assert q_vecs.shape == (2, 8)
    assert validate_unit_vectors(q_vecs)
    assert stub.recorded_batch_sizes[-1] == 16
    assert all(s.startswith("query: ") for s in stub.recorded_inputs[:2])

    empty_vecs = encoder.encode_documents([])
    assert empty_vecs.shape == (0, 8)
    assert validate_unit_vectors(empty_vecs)

    # Un modelo sin MRL debe rechazar truncate_dim explícitamente.
    with pytest.raises(ValueError, match="MRL"):
        SentenceTransformerEncoder(
            "intfloat/multilingual-e5-small",
            truncate_dim=128,
            model=_StubSentenceTransformer(dim=384),
        )


def test_encode_catalog_dataframe_and_persistence_roundtrip(tmp_path: Path) -> None:
    catalog_df = pd.DataFrame(
        [
            {
                "product_id": "B088HPZYZ8",
                "title": "Nan ExpertPRO sin lactosa",
                "brand": "NAN",
                "color": None,
                "text": "<p>Leche infantil <b>sin lactosa</b></p>",
            },
            {
                "product_id": "B000TEST02",
                "title": "Estante flotante madera",
                "brand": "MarcaX",
                "color": "Blanco",
                "text": "Estante de pared sin taladro",
            },
        ]
    )
    stub = _StubSentenceTransformer(dim=12)
    encoder = SentenceTransformerEncoder(
        "Snowflake/snowflake-arctic-embed-m-v2.0",
        device="cpu",
        model=stub,
    )
    vectors = encode_catalog_dataframe(encoder, catalog_df, strategy="clean_html")
    assert vectors.shape == (2, 12)
    assert validate_unit_vectors(vectors)
    assert stub.recorded_inputs[0] == "Leche infantil sin lactosa"

    prefix = tmp_path / "embeddings_test"
    pids = catalog_df["product_id"].tolist()
    npy_path, meta_path = save_embedding_matrix(
        vectors, pids, prefix, metadata=encoder.metadata()
    )
    assert npy_path.exists() and meta_path.exists()

    loaded_vecs, meta = load_embedding_matrix(prefix, expected_product_ids=pids)
    assert np.allclose(loaded_vecs, vectors, atol=1e-6)
    assert meta["num_vectors"] == 2

    with pytest.raises(ValueError, match="no coinciden"):
        load_embedding_matrix(prefix, expected_product_ids=list(reversed(pids)))


def test_faiss_flat_oracle_matmul_canaries_sentinel_and_nan_brand() -> None:
    rng = np.random.default_rng(123)
    raw_corpus = rng.normal(size=(5, 16)).astype(np.float32)
    corpus_vecs = l2_normalize(raw_corpus)
    raw_queries = rng.normal(size=(3, 16)).astype(np.float32)
    query_vecs = l2_normalize(raw_queries)

    catalog_df = pd.DataFrame(
        [
            {
                "product_id": "B088HPZYZ8",
                "title": "Nan ExpertPRO sin lactosa",
                "brand": "NAN",
                "color": None,
            },
            {
                "product_id": "P2",
                "title": "Estante sin taladro",
                "brand": "MarcaA",
                "color": "Blanco",
            },
            {
                "product_id": "P3",
                "title": "Funda iPad Air 4",
                "brand": None,
                "color": "Negro",
            },
            {
                "product_id": "P4",
                "title": "Base tapizada 160x200",
                "brand": "MarcaB",
                "color": "Gris",
            },
            {
                "product_id": "P5",
                "title": "Lentejas ecológicas",
                "brand": "MarcaC",
                "color": None,
            },
        ]
    )

    oracle = FaissFlatOracle.from_catalog(corpus_vecs, catalog_df, num_threads=1)
    assert oracle.ntotal == 5
    assert oracle.dim == 16

    # 1. Equivalencia exacta con producto matricial manual en NumPy.
    matmul_report = oracle.verify_matmul_equivalence(query_vecs, top_k=5, atol=1e-5)
    assert matmul_report.passed is True
    assert matmul_report.max_score_abs_diff <= 1e-5
    assert matmul_report.exact_id_match_rate == 1.0

    # 2. Autorrecuperación de queries canarias (Top-1 con score ~ 1.0).
    canary_report = oracle.verify_canary_self_retrieval(sample_size=5, seed=7)
    assert canary_report.passed is True
    assert canary_report.top1_hits == 5
    assert canary_report.min_self_score == pytest.approx(1.0, abs=1e-4)

    # 3. Manejo explícito del centinela -1 cuando top_k > ntotal y preservación de marca 'NAN'.
    hits = oracle.search_vector(corpus_vecs[0], top_k=10)
    assert len(hits) == 5
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert hits[0].product_id == "B088HPZYZ8"
    assert hits[0].brand == "NAN"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    # 4. Integración directa con evaluate_rankings.
    queries_df = pd.DataFrame({"query_id": ["Q1", "Q2"]})
    rankings = oracle.search_batch(queries_df, corpus_vecs[:2], top_k=3)
    qrels = {
        "Q1": {"B088HPZYZ8": "E", "P2": "I"},
        "Q2": {"P2": "E", "B088HPZYZ8": "I"},
    }
    summary = evaluate_rankings(rankings, qrels, k=3)
    assert summary.ndcg_at_k == pytest.approx(1.0, abs=1e-6)
    assert summary.mrr_at_k == pytest.approx(1.0, abs=1e-6)

    # 5. Benchmark de latencia mono-hilo con warmup.
    bench = oracle.benchmark_latency(
        query_vecs, top_k=5, warmup_runs=2, measured_runs=5
    )
    assert bench.faiss_num_threads == 1
    assert bench.p50_ms >= 0.0
    assert bench.p95_ms >= bench.p50_ms


def test_faiss_flat_oracle_rejects_invalid_contracts() -> None:
    unnormalized = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="norma L2"):
        FaissFlatOracle(unnormalized, ["P1", "P2"])

    unit = l2_normalize(unnormalized)
    with pytest.raises(ValueError, match="duplicados"):
        FaissFlatOracle(unit, ["P1", "P1"])

    oracle = FaissFlatOracle(unit, ["P1", "P2"])
    wrong_dim_query = l2_normalize(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="Dimensión"):
        oracle.search_vector(wrong_dim_query, top_k=2)
