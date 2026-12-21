"""Oráculo exacto de búsqueda vectorial basado en FAISS IndexFlatIP."""

import time
from collections.abc import Sequence
from typing import Self

import faiss
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.embeddings import as_contiguous_float32, validate_unit_vectors

type CatalogMetadataTuple = tuple[str | None, str | None, str | None]


def _optional_str(value: object) -> str | None:
    """Preserva cadenas válidas (incluida la marca 'NAN') y convierte nulos a None."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return str(value)


class OracleSearchResult(BaseModel):
    """Resultado normalizado de búsqueda exacta en FAISS Flat."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    rank: int = Field(ge=1)
    title: str | None = None
    brand: str | None = None
    color: str | None = None
    score: float


class MatmulVerificationReport(BaseModel):
    """Resultado de contrastar FAISS IndexFlatIP frente al producto matricial en NumPy."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    num_queries: int
    top_k: int
    max_score_abs_diff: float
    exact_id_match_rate: float


class CanaryVerificationReport(BaseModel):
    """Resultado de autorrecuperación (Top-1) sobre vectores canarios del catálogo."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    sample_size: int
    top1_hits: int
    min_self_score: float


class LatencyBenchmark(BaseModel):
    """Estadísticos de latencia por consulta en régimen estacionario."""

    model_config = ConfigDict(frozen=True)

    num_queries: int
    top_k: int
    warmup_runs: int
    measured_runs: int
    faiss_num_threads: int
    p50_ms: float
    p95_ms: float
    mean_ms: float


class FaissFlatOracle:
    """Índice exacto FAISS IndexFlatIP sobre vectores normalizados L2 (= coseno)."""

    def __init__(
        self,
        vectors: np.ndarray,
        product_ids: Sequence[str],
        metadata_by_id: dict[str, CatalogMetadataTuple] | None = None,
        *,
        num_threads: int = 1,
        require_unit_norm: bool = True,
    ) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads debe ser mayor que 0.")

        matrix = as_contiguous_float32(vectors)
        if matrix.shape[0] == 0:
            raise ValueError("No se puede construir el oráculo con una matriz vacía.")
        if require_unit_norm and not validate_unit_vectors(matrix):
            raise ValueError(
                "FaissFlatOracle requiere vectores float32 contiguos con norma L2 = 1.0."
            )

        ids = [str(pid) for pid in product_ids]
        if len(ids) != matrix.shape[0]:
            raise ValueError(
                f"product_ids ({len(ids)}) y filas de vectors ({matrix.shape[0]}) no coinciden."
            )
        if len(set(ids)) != len(ids):
            raise ValueError("product_ids contiene identificadores duplicados.")

        self._num_threads = num_threads
        self._require_unit_norm = require_unit_norm
        self._vectors = matrix
        self._product_ids = ids
        self._dim = int(matrix.shape[1])
        self._metadata: dict[str, CatalogMetadataTuple] = metadata_by_id or {}

        faiss.omp_set_num_threads(self._num_threads)
        self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(self._vectors)

    @classmethod
    def from_catalog(
        cls,
        vectors: np.ndarray,
        catalog_df: pd.DataFrame,
        *,
        num_threads: int = 1,
        require_unit_norm: bool = True,
    ) -> Self:
        """Construye el oráculo alineado con las filas de un DataFrame de catálogo."""
        required_cols = {"product_id", "title", "brand", "color"}
        missing = required_cols.difference(catalog_df.columns)
        if missing:
            raise ValueError(
                f"Faltan columnas obligatorias en catalog_df: {sorted(missing)}."
            )

        product_ids: list[str] = []
        metadata_by_id: dict[str, CatalogMetadataTuple] = {}
        for _, row in catalog_df.iterrows():
            pid = str(row["product_id"])
            product_ids.append(pid)
            metadata_by_id[pid] = (
                _optional_str(row["title"]),
                _optional_str(row["brand"]),
                _optional_str(row["color"]),
            )

        return cls(
            vectors=vectors,
            product_ids=product_ids,
            metadata_by_id=metadata_by_id,
            num_threads=num_threads,
            require_unit_norm=require_unit_norm,
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    @property
    def product_ids(self) -> list[str]:
        return list(self._product_ids)

    def _prepare_queries(self, query_vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(query_vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        q_mat = as_contiguous_float32(arr)
        if q_mat.shape[1] != self._dim:
            raise ValueError(
                f"Dimensión de consultas ({q_mat.shape[1]}) distinta a la del índice ({self._dim})."
            )
        if self._require_unit_norm and not validate_unit_vectors(q_mat):
            raise ValueError(
                "Las consultas deben ser vectores float32 contiguos con norma L2 = 1.0."
            )
        return q_mat

    def search_vectors(
        self,
        query_vectors: np.ndarray,
        *,
        top_k: int = 10,
    ) -> list[list[OracleSearchResult]]:
        """Ejecuta búsqueda exacta por lote filtrando explícitamente el centinela -1."""
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que 0.")

        q_mat = self._prepare_queries(query_vectors)
        if q_mat.shape[0] == 0:
            return []

        faiss.omp_set_num_threads(self._num_threads)
        scores_mat, indices_mat = self._index.search(q_mat, top_k)

        batch_results: list[list[OracleSearchResult]] = []
        for row_scores, row_indices in zip(scores_mat, indices_mat, strict=True):
            hits: list[OracleSearchResult] = []
            rank = 1
            for score_val, vec_idx in zip(row_scores, row_indices, strict=True):
                idx = int(vec_idx)
                if idx < 0:
                    continue
                pid = self._product_ids[idx]
                title, brand, color = self._metadata.get(pid, (None, None, None))
                hits.append(
                    OracleSearchResult(
                        product_id=pid,
                        rank=rank,
                        title=title,
                        brand=brand,
                        color=color,
                        score=float(score_val),
                    )
                )
                rank += 1
            batch_results.append(hits)

        return batch_results

    def search_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 10,
    ) -> list[OracleSearchResult]:
        """Ejecuta búsqueda exacta para un único vector de consulta."""
        q_mat = self._prepare_queries(query_vector)
        if q_mat.shape[0] != 1:
            raise ValueError(
                f"search_vector espera exactamente 1 consulta, recibió {q_mat.shape[0]}."
            )
        return self.search_vectors(q_mat, top_k=top_k)[0]

    def search_batch(
        self,
        queries_df: pd.DataFrame,
        query_vectors: np.ndarray,
        *,
        top_k: int = 10,
        id_column: str = "query_id",
    ) -> dict[str, list[str]]:
        """Devuelve {query_id: [product_id, ...]} listo para evaluate_rankings."""
        if id_column not in queries_df.columns:
            raise ValueError(f"Columna {id_column!r} ausente en queries_df.")
        q_mat = self._prepare_queries(query_vectors)
        if len(queries_df) != q_mat.shape[0]:
            raise ValueError(
                f"queries_df ({len(queries_df)}) y query_vectors ({q_mat.shape[0]}) no coinciden."
            )

        results = self.search_vectors(q_mat, top_k=top_k)
        rankings: dict[str, list[str]] = {}
        for query_id, hits in zip(
            queries_df[id_column].tolist(), results, strict=True
        ):
            rankings[str(query_id)] = [hit.product_id for hit in hits]
        return rankings

    def verify_matmul_equivalence(
        self,
        query_vectors: np.ndarray,
        *,
        top_k: int = 10,
        atol: float = 1e-5,
    ) -> MatmulVerificationReport:
        """Verifica que FAISS IndexFlatIP coincide con query_vectors @ corpus.T."""
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que 0.")

        q_mat = self._prepare_queries(query_vectors)
        effective_k = min(top_k, self.ntotal)
        faiss_results = self.search_vectors(q_mat, top_k=top_k)
        manual_scores = q_mat @ self._vectors.T

        max_diff = 0.0
        total_slots = 0
        exact_id_matches = 0
        ranking_valid = True

        for row_idx, hits in enumerate(faiss_results):
            if len(hits) != effective_k:
                ranking_valid = False
                continue

            row_manual = manual_scores[row_idx]
            sorted_idx = np.argsort(-row_manual, kind="stable")[:effective_k]
            expected_scores = row_manual[sorted_idx]
            expected_ids = [self._product_ids[int(i)] for i in sorted_idx]

            for pos, hit in enumerate(hits):
                total_slots += 1
                diff = abs(hit.score - float(expected_scores[pos]))
                if diff > max_diff:
                    max_diff = diff
                if hit.product_id == expected_ids[pos]:
                    exact_id_matches += 1
                else:
                    # Permite desempate distinto solo si los scores coinciden dentro de atol.
                    hit_pos = self._product_ids.index(hit.product_id)
                    if abs(float(row_manual[hit_pos]) - float(expected_scores[pos])) > atol:
                        ranking_valid = False

        match_rate = exact_id_matches / total_slots if total_slots > 0 else 0.0
        passed = ranking_valid and max_diff <= atol
        return MatmulVerificationReport(
            passed=passed,
            num_queries=int(q_mat.shape[0]),
            top_k=effective_k,
            max_score_abs_diff=float(max_diff),
            exact_id_match_rate=float(match_rate),
        )

    def verify_canary_self_retrieval(
        self,
        *,
        sample_size: int = 20,
        seed: int = 42,
        score_atol: float = 1e-4,
    ) -> CanaryVerificationReport:
        """Comprueba autorrecuperación Top-1 (score ~ 1.0) sobre vectores canarios."""
        if sample_size <= 0:
            raise ValueError("sample_size debe ser mayor que 0.")

        k = min(sample_size, self.ntotal)
        rng = np.random.default_rng(seed)
        sampled_indices = rng.choice(self.ntotal, size=k, replace=False)
        canary_queries = np.ascontiguousarray(
            self._vectors[sampled_indices], dtype=np.float32
        )

        results = self.search_vectors(canary_queries, top_k=1)
        hits = 0
        min_score = 1.0
        for idx, res in zip(sampled_indices, results, strict=True):
            if not res:
                min_score = -1.0
                continue
            top1 = res[0]
            min_score = min(min_score, top1.score)
            expected_id = self._product_ids[int(idx)]
            if top1.product_id == expected_id and abs(top1.score - 1.0) <= score_atol:
                hits += 1

        return CanaryVerificationReport(
            passed=(hits == k),
            sample_size=k,
            top1_hits=hits,
            min_self_score=float(min_score),
        )

    def benchmark_latency(
        self,
        query_vectors: np.ndarray,
        *,
        top_k: int = 10,
        warmup_runs: int = 5,
        measured_runs: int = 50,
    ) -> LatencyBenchmark:
        """Mide latencia p50/p95 por consulta individual tras warmup en régimen mono-hilo."""
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que 0.")
        if warmup_runs < 0 or measured_runs <= 0:
            raise ValueError("warmup_runs debe ser >= 0 y measured_runs > 0.")

        q_mat = self._prepare_queries(query_vectors)
        if q_mat.shape[0] == 0:
            raise ValueError("Se requiere al menos una consulta para el benchmark.")

        faiss.omp_set_num_threads(self._num_threads)
        single_queries = [
            np.ascontiguousarray(q_mat[i : i + 1], dtype=np.float32)
            for i in range(q_mat.shape[0])
        ]

        for _ in range(warmup_runs):
            for q in single_queries:
                self._index.search(q, top_k)

        timings_ms: list[float] = []
        for _ in range(measured_runs):
            for q in single_queries:
                t0 = time.perf_counter()
                self._index.search(q, top_k)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(timings_ms, dtype=np.float64)
        return LatencyBenchmark(
            num_queries=int(q_mat.shape[0]),
            top_k=top_k,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            faiss_num_threads=self._num_threads,
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            mean_ms=float(np.mean(arr)),
        )
