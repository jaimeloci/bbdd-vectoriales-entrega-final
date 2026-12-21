"""Baseline léxico BM25 sobre el catálogo de Aurum Market."""

import re
import unicodedata
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from src.config import DEFAULT_TOP_K
from src.preprocessing import TextStrategy, build_document_text

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize_spanish(text: str | None) -> list[str]:
    """Tokeniza texto en español de forma determinista sin dependencias externas.

    - Convierte a minúsculas.
    - Normaliza Unicode (NFKD) y elimina diacríticos (ej. 'colchón' -> 'colchon').
    - Extrae tokens alfanuméricos preservando medidas y referencias (ej. '160x200').
    - No elimina stopwords para conservar partículas de negación ('sin', 'no').
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )
    return _TOKEN_PATTERN.findall(without_accents)


class LexicalSearchResult(BaseModel):
    """Resultado normalizado de una búsqueda léxica."""

    product_id: str
    rank: int
    title: str | None = None
    brand: str | None = None
    color: str | None = None
    score: float


class BM25Retriever:
    """Índice léxico BM25Okapi reproducible sobre el catálogo de productos."""

    def __init__(
        self,
        product_ids: list[str],
        titles: list[str | None],
        brands: list[str | None],
        colors: list[str | None],
        tokenized_corpus: list[list[str]],
        *,
        strategy: TextStrategy = "clean_html",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not product_ids:
            raise ValueError("El catálogo no puede estar vacío.")
        if len(product_ids) != len(tokenized_corpus):
            raise ValueError("product_ids y tokenized_corpus deben tener igual longitud.")

        self.product_ids = product_ids
        self.titles = titles
        self.brands = brands
        self.colors = colors
        self.strategy: TextStrategy = strategy
        self.k1 = k1
        self.b = b
        self._bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)

    @classmethod
    def from_catalog(
        cls,
        catalog_df: pd.DataFrame,
        *,
        strategy: TextStrategy = "clean_html",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> Self:
        """Construye el índice BM25 a partir de un DataFrame cargado con load_catalog."""
        documents = [
            build_document_text(row, strategy=strategy)
            for _, row in catalog_df.iterrows()
        ]
        tokenized_corpus = [tokenize_spanish(doc) for doc in documents]

        return cls(
            product_ids=catalog_df["product_id"].tolist(),
            titles=catalog_df["title"].tolist(),
            brands=catalog_df["brand"].tolist(),
            colors=catalog_df["color"].tolist(),
            tokenized_corpus=tokenized_corpus,
            strategy=strategy,
            k1=k1,
            b=b,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        brand_filter: str | None = None,
    ) -> list[LexicalSearchResult]:
        """Recupera los top_k productos más relevantes según BM25Okapi."""
        if top_k <= 0:
            raise ValueError("top_k debe ser un entero positivo.")

        query_tokens = tokenize_spanish(query)
        if not query_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float64)

        if brand_filter is not None:
            candidate_indices = [
                idx for idx, brand in enumerate(self.brands) if brand == brand_filter
            ]
            if not candidate_indices:
                return []
        else:
            candidate_indices = list(range(len(self.product_ids)))

        # Ordenación determinista: mayor score primero; empate por índice original.
        candidate_indices.sort(key=lambda idx: (-scores[idx], idx))
        selected = candidate_indices[:top_k]

        return [
            LexicalSearchResult(
                product_id=self.product_ids[idx],
                rank=rank,
                title=self.titles[idx],
                brand=self.brands[idx],
                color=self.colors[idx],
                score=float(scores[idx]),
            )
            for rank, idx in enumerate(selected, start=1)
        ]

    def search_batch(
        self,
        queries_df: pd.DataFrame,
        *,
        top_k: int = DEFAULT_TOP_K,
        query_id_col: str = "query_id",
        query_text_col: str = "query_text",
    ) -> dict[str, list[LexicalSearchResult]]:
        """Ejecuta búsqueda por lotes sobre un DataFrame de consultas."""
        results: dict[str, list[LexicalSearchResult]] = {}
        for _, row in queries_df.iterrows():
            qid = str(row[query_id_col])
            qtext = str(row[query_text_col])
            results[qid] = self.search(qtext, top_k=top_k)
        return results
