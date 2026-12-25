"""Control de altas y detección de duplicados sobre el catálogo vectorial."""

import csv
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import DEFAULT_TOP_K
from src.embeddings import TextEncoder, as_contiguous_float32
from src.evaluate import save_json_artifact
from src.preprocessing import (
    TextStrategy,
    build_document_text,
    normalize_for_duplicate_check,
)
from src.search import SearchResult

_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_DUPLICATE_VECTOR_THRESHOLD: float = 0.68
DEFAULT_SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)


class CandidateSearcher(Protocol):
    """Interfaz mínima del motor vectorial para recuperar candidatos de duplicados."""

    @property
    def collection_name(self) -> str: ...

    def search_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = DEFAULT_TOP_K,
        brand_filter: str | None = None,
        active_only: bool = False,
        hnsw_ef: int | None = None,
    ) -> list[SearchResult]: ...


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value).strip()
    return text if text != "" else None


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize_title_for_duplicates(title: str | None) -> set[str]:
    """Normaliza un título y extrae tokens alfanuméricos sin diacríticos."""
    normalized = normalize_for_duplicate_check(title)
    if not normalized:
        return set()
    ascii_folded = _strip_diacritics(normalized)
    return set(_ALNUM_TOKEN_RE.findall(ascii_folded))


def compute_title_similarity(
    incoming_title: str | None,
    candidate_title: str | None,
) -> float:
    """Calcula similitud léxica Dice/F1 en [0, 1] entre títulos normalizados."""
    incoming_tokens = tokenize_title_for_duplicates(incoming_title)
    candidate_tokens = tokenize_title_for_duplicates(candidate_title)
    if not incoming_tokens or not candidate_tokens:
        return 0.0
    overlap = len(incoming_tokens.intersection(candidate_tokens))
    return (2.0 * overlap) / (len(incoming_tokens) + len(candidate_tokens))


def check_brand_match(
    incoming_brand: str | None,
    candidate_brand: str | None,
) -> bool | None:
    """Compara marca entrante y candidata con fines de auditoría preservando 'NAN'."""
    inc = _optional_str(incoming_brand)
    cand = _optional_str(candidate_brand)
    if inc is None or cand is None:
        return None
    return inc.lower() == cand.lower()


class DuplicateFeatures(BaseModel):
    """Señales extraídas de Qdrant para evaluar si una ficha entrante es duplicada."""

    model_config = ConfigDict(frozen=True)

    incoming_id: str
    incoming_title: str | None = None
    incoming_brand: str | None = None
    matched_product_id: str | None = None
    matched_title: str | None = None
    matched_brand: str | None = None
    vector_score: float = 0.0
    second_product_id: str | None = None
    second_score: float | None = None
    score_margin: float = 0.0
    title_similarity: float = 0.0
    brand_match: bool | None = None
    candidate_ids: list[str] = Field(default_factory=list)


class DuplicateDecisionRule(BaseModel):
    """Regla parsimoniosa y serializable para clasificar altas potencialmente duplicadas."""

    model_config = ConfigDict(frozen=True)

    vector_threshold: float = Field(
        default=DEFAULT_DUPLICATE_VECTOR_THRESHOLD,
        ge=-1.0,
        le=1.0,
    )
    min_margin: float = Field(default=0.0, ge=0.0, le=2.0)
    min_title_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    candidate_k: int = Field(default=DEFAULT_TOP_K, gt=0)
    text_strategy: TextStrategy = "clean_html"

    def decide(self, features: DuplicateFeatures) -> tuple[bool, str]:
        """Aplica la regla calibrada devolviendo (es_duplicado, motivo)."""
        if features.matched_product_id is None:
            return False, "no_candidates"
        if features.vector_score < self.vector_threshold:
            return False, "below_vector_threshold"
        if self.min_margin > 0.0 and features.score_margin < self.min_margin:
            return False, "below_min_margin"
        if (
            self.min_title_similarity > 0.0
            and features.title_similarity < self.min_title_similarity
        ):
            return False, "below_min_title_similarity"
        return True, "accepted"


class DuplicatePrediction(BaseModel):
    """Decisión estructurada de control de altas respetando el contrato de salida."""

    model_config = ConfigDict(frozen=True)

    incoming_id: str
    predicted_duplicate: bool
    matched_product_id: str | None = None
    score: float
    decision_reason: str
    features: DuplicateFeatures

    @model_validator(mode="after")
    def _validate_match_contract(self) -> Self:
        if self.predicted_duplicate and not self.matched_product_id:
            raise ValueError(
                "Una predicción positiva debe señalar un matched_product_id válido."
            )
        if not self.predicted_duplicate and self.matched_product_id is not None:
            raise ValueError(
                "Una predicción negativa debe dejar matched_product_id en None."
            )
        return self


class DuplicateEvaluationMetrics(BaseModel):
    """Métricas de clasificación y recuperación de referencia sobre desarrollo."""

    model_config = ConfigDict(frozen=True)

    total: int
    total_positives: int
    total_negatives: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    exact_reference_hits: int
    exact_reference_recall: float
    top1_reference_hits: int
    topk_reference_hits: int
    false_positive_ids: list[str]
    false_negative_ids: list[str]


class ThresholdSweepPoint(BaseModel):
    """Punto de sensibilidad Precision/Recall/F1 para un umbral vectorial concreto."""

    model_config = ConfigDict(frozen=True)

    vector_threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    exact_reference_hits: int


class DuplicateOracleComparison(BaseModel):
    """Comparativa de fidelidad ANN frente al oráculo exacto sobre fichas entrantes."""

    model_config = ConfigDict(frozen=True)

    total_items: int
    top1_exact_matches: int
    top1_agreement_rate: float
    mean_recall_at_k_ann: float
    mismatched_incoming_ids: list[str]


def extract_duplicate_features(
    incoming_id: str,
    candidates: Sequence[SearchResult],
    *,
    incoming_title: str | None = None,
    incoming_brand: str | None = None,
) -> DuplicateFeatures:
    """Construye DuplicateFeatures a partir del ranking devuelto por el motor vectorial."""
    clean_title = _optional_str(incoming_title)
    clean_brand = _optional_str(incoming_brand)

    if not candidates:
        return DuplicateFeatures(
            incoming_id=incoming_id,
            incoming_title=clean_title,
            incoming_brand=clean_brand,
        )

    top1 = candidates[0]
    top2 = candidates[1] if len(candidates) >= 2 else None
    margin = float(top1.score - top2.score) if top2 is not None else float(top1.score)

    return DuplicateFeatures(
        incoming_id=incoming_id,
        incoming_title=clean_title,
        incoming_brand=clean_brand,
        matched_product_id=top1.product_id,
        matched_title=top1.title,
        matched_brand=top1.brand,
        vector_score=float(top1.score),
        second_product_id=top2.product_id if top2 is not None else None,
        second_score=float(top2.score) if top2 is not None else None,
        score_margin=margin,
        title_similarity=compute_title_similarity(clean_title, top1.title),
        brand_match=check_brand_match(clean_brand, top1.brand),
        candidate_ids=[hit.product_id for hit in candidates],
    )


def predict_from_features(
    features_list: Sequence[DuplicateFeatures],
    rule: DuplicateDecisionRule,
) -> list[DuplicatePrediction]:
    """Aplica una DuplicateDecisionRule sobre señales ya extraídas sin reconsultar Qdrant."""
    predictions: list[DuplicatePrediction] = []
    for features in features_list:
        is_dup, reason = rule.decide(features)
        predictions.append(
            DuplicatePrediction(
                incoming_id=features.incoming_id,
                predicted_duplicate=is_dup,
                matched_product_id=features.matched_product_id if is_dup else None,
                score=features.vector_score,
                decision_reason=reason,
                features=features,
            )
        )
    return predictions


class DuplicateDetector:
    """Genera candidatos en Qdrant usando codificación simétrica y aplica la regla."""

    def __init__(
        self,
        searcher: CandidateSearcher,
        encoder: TextEncoder,
        *,
        strategy: TextStrategy = "clean_html",
    ) -> None:
        self._searcher = searcher
        self._encoder = encoder
        self._strategy: TextStrategy = strategy

    @property
    def strategy(self) -> TextStrategy:
        return self._strategy

    def encode_incoming(
        self,
        incoming_df: pd.DataFrame,
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Codifica fichas entrantes con encode_duplicates y el mismo contrato del catálogo."""
        texts = [
            build_document_text(row, strategy=self._strategy)
            for _, row in incoming_df.iterrows()
        ]
        titles = (
            [_optional_str(v) for v in incoming_df["title"].tolist()]
            if "title" in incoming_df.columns
            else None
        )
        return self._encoder.encode_duplicates(
            texts,
            titles=titles,
            batch_size=batch_size,
        )

    def inspect_dataframe(
        self,
        incoming_df: pd.DataFrame,
        *,
        candidate_k: int = DEFAULT_TOP_K,
        hnsw_ef: int | None = None,
        vectors: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> list[DuplicateFeatures]:
        """Recupera candidatos sin filtro de marca y extrae señales por ficha entrante."""
        if candidate_k <= 0:
            raise ValueError("candidate_k debe ser mayor que 0.")
        if "incoming_id" not in incoming_df.columns:
            raise ValueError("Columna 'incoming_id' ausente en incoming_df.")
        if incoming_df.empty:
            return []

        if vectors is None:
            q_mat = as_contiguous_float32(
                self.encode_incoming(incoming_df, batch_size=batch_size)
            )
        else:
            q_mat = as_contiguous_float32(vectors)

        if len(incoming_df) != q_mat.shape[0]:
            raise ValueError(
                f"incoming_df ({len(incoming_df)}) y vectors ({q_mat.shape[0]}) no coinciden."
            )

        features_list: list[DuplicateFeatures] = []
        for idx, (_, row) in enumerate(incoming_df.iterrows()):
            incoming_id = str(row["incoming_id"]).strip()
            candidates = self._searcher.search_vector(
                q_mat[idx],
                top_k=candidate_k,
                brand_filter=None,
                active_only=False,
                hnsw_ef=hnsw_ef,
            )
            features_list.append(
                extract_duplicate_features(
                    incoming_id=incoming_id,
                    candidates=candidates,
                    incoming_title=_optional_str(row.get("title")),
                    incoming_brand=_optional_str(row.get("brand")),
                )
            )
        return features_list

    def predict_dataframe(
        self,
        incoming_df: pd.DataFrame,
        rule: DuplicateDecisionRule,
        *,
        hnsw_ef: int | None = None,
        vectors: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> list[DuplicatePrediction]:
        """Ejecuta recuperación de candidatos y aplica la regla de decisión calibrada."""
        features_list = self.inspect_dataframe(
            incoming_df,
            candidate_k=rule.candidate_k,
            hnsw_ef=hnsw_ef,
            vectors=vectors,
            batch_size=batch_size,
        )
        return predict_from_features(features_list, rule)


def evaluate_duplicate_predictions(
    predictions: Sequence[DuplicatePrediction],
    ground_truth_df: pd.DataFrame,
) -> DuplicateEvaluationMetrics:
    """Calcula Precision, Recall, F1-Score y acierto exacto sobre reference_product_id."""
    required_cols = {"incoming_id", "is_duplicate"}
    missing = required_cols - set(ground_truth_df.columns)
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas en ground_truth_df: {sorted(missing)}"
        )
    if ground_truth_df.empty:
        raise ValueError("ground_truth_df no puede estar vacío.")

    pred_by_id: dict[str, DuplicatePrediction] = {}
    for pred in predictions:
        if pred.incoming_id in pred_by_id:
            raise ValueError(
                f"incoming_id duplicado en predicciones: {pred.incoming_id!r}."
            )
        pred_by_id[pred.incoming_id] = pred

    has_ref = "reference_product_id" in ground_truth_df.columns
    tp = fp = tn = fn = 0
    exact_ref_hits = top1_ref_hits = topk_ref_hits = 0
    fp_ids: list[str] = []
    fn_ids: list[str] = []

    for _, row in ground_truth_df.iterrows():
        inc_id = str(row["incoming_id"]).strip()
        if inc_id not in pred_by_id:
            raise ValueError(f"Falta predicción para incoming_id={inc_id!r}.")

        pred = pred_by_id[inc_id]
        truth = bool(row["is_duplicate"])
        ref_id = _optional_str(row.get("reference_product_id")) if has_ref else None

        if truth and ref_id is not None:
            if pred.features.matched_product_id == ref_id:
                top1_ref_hits += 1
            if ref_id in pred.features.candidate_ids:
                topk_ref_hits += 1

        if pred.predicted_duplicate and truth:
            tp += 1
            if ref_id is not None and pred.matched_product_id == ref_id:
                exact_ref_hits += 1
        elif pred.predicted_duplicate and not truth:
            fp += 1
            fp_ids.append(inc_id)
        elif not pred.predicted_duplicate and not truth:
            tn += 1
        else:
            fn += 1
            fn_ids.append(inc_id)

    total_positives = tp + fn
    total_negatives = tn + fp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_positives if total_positives > 0 else 0.0
    f1_score = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    exact_ref_recall = (
        exact_ref_hits / total_positives if total_positives > 0 else 0.0
    )

    return DuplicateEvaluationMetrics(
        total=tp + fp + tn + fn,
        total_positives=total_positives,
        total_negatives=total_negatives,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        exact_reference_hits=exact_ref_hits,
        exact_reference_recall=exact_ref_recall,
        top1_reference_hits=top1_ref_hits,
        topk_reference_hits=topk_ref_hits,
        false_positive_ids=fp_ids,
        false_negative_ids=fn_ids,
    )


def sweep_vector_thresholds(
    features_list: Sequence[DuplicateFeatures],
    ground_truth_df: pd.DataFrame,
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
    *,
    min_margin: float = 0.0,
    min_title_similarity: float = 0.0,
) -> list[ThresholdSweepPoint]:
    """Evalúa una rejilla de umbrales vectoriales sobre señales ya recuperadas."""
    points: list[ThresholdSweepPoint] = []
    for threshold in thresholds:
        rule = DuplicateDecisionRule(
            vector_threshold=float(threshold),
            min_margin=min_margin,
            min_title_similarity=min_title_similarity,
        )
        preds = predict_from_features(features_list, rule)
        metrics = evaluate_duplicate_predictions(preds, ground_truth_df)
        points.append(
            ThresholdSweepPoint(
                vector_threshold=float(threshold),
                true_positives=metrics.true_positives,
                false_positives=metrics.false_positives,
                true_negatives=metrics.true_negatives,
                false_negatives=metrics.false_negatives,
                precision=metrics.precision,
                recall=metrics.recall,
                f1_score=metrics.f1_score,
                exact_reference_hits=metrics.exact_reference_hits,
            )
        )
    return points


def compare_candidates_with_oracle(
    features_list: Sequence[DuplicateFeatures],
    exact_rankings: Mapping[str, Sequence[str]],
    *,
    k: int = DEFAULT_TOP_K,
) -> DuplicateOracleComparison:
    """Mide acuerdo Top-1 y Recall@k_ANN entre candidatos de Qdrant y un oráculo exacto."""
    if k <= 0:
        raise ValueError("k debe ser mayor que 0.")
    if not features_list:
        raise ValueError("features_list no puede estar vacío.")

    top1_matches = 0
    recalls: list[float] = []
    mismatched: list[str] = []

    for feat in features_list:
        if feat.incoming_id not in exact_rankings:
            raise ValueError(
                f"Falta ranking exacto para incoming_id={feat.incoming_id!r}."
            )
        exact_top = list(exact_rankings[feat.incoming_id])[:k]
        ann_top = list(feat.candidate_ids)[:k]

        exact_top1 = exact_top[0] if exact_top else None
        if feat.matched_product_id == exact_top1:
            top1_matches += 1
        else:
            mismatched.append(feat.incoming_id)

        if exact_top:
            hits = len(set(ann_top).intersection(exact_top))
            recalls.append(hits / len(exact_top))
        else:
            recalls.append(0.0)

    total = len(features_list)
    return DuplicateOracleComparison(
        total_items=total,
        top1_exact_matches=top1_matches,
        top1_agreement_rate=top1_matches / total,
        mean_recall_at_k_ann=sum(recalls) / total,
        mismatched_incoming_ids=mismatched,
    )


def export_duplicate_results_csv(
    predictions: Sequence[DuplicatePrediction],
    output_path: Path,
    *,
    ordered_incoming_ids: Sequence[str] | None = None,
) -> Path:
    """Exporta outputs/resultados_duplicados.csv validando el contrato oficial."""
    if not predictions:
        raise ValueError("No hay predicciones de duplicados para exportar.")

    pred_by_id: dict[str, DuplicatePrediction] = {}
    for pred in predictions:
        if pred.incoming_id in pred_by_id:
            raise ValueError(
                f"incoming_id duplicado al exportar: {pred.incoming_id!r}."
            )
        pred_by_id[pred.incoming_id] = pred

    if ordered_incoming_ids is not None:
        ordered_ids = [str(item).strip() for item in ordered_incoming_ids]
        if (
            set(ordered_ids) != set(pred_by_id.keys())
            or len(ordered_ids) != len(pred_by_id)
        ):
            raise ValueError(
                "ordered_incoming_ids no coincide exactamente con las predicciones."
            )
    else:
        ordered_ids = [pred.incoming_id for pred in predictions]

    rows: list[dict[str, object]] = []
    for inc_id in ordered_ids:
        pred = pred_by_id[inc_id]
        if pred.predicted_duplicate and not pred.matched_product_id:
            raise ValueError(
                f"Predicción positiva sin matched_product_id en {inc_id!r}."
            )
        rows.append(
            {
                "incoming_id": inc_id,
                "predicted_duplicate": "true" if pred.predicted_duplicate else "false",
                "matched_product_id": (
                    pred.matched_product_id if pred.predicted_duplicate else ""
                ),
                "score": round(float(pred.score), 6),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "incoming_id",
                "predicted_duplicate",
                "matched_product_id",
                "score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def update_final_config_duplicates(
    final_config_path: Path,
    duplicates_block: Mapping[str, Any],
) -> Path:
    """Actualiza solo el bloque duplicates de outputs/final_config.json."""
    if final_config_path.exists():
        payload: dict[str, Any] = json.loads(
            final_config_path.read_text(encoding="utf-8")
        )
    else:
        payload = {}

    payload["duplicates"] = dict(duplicates_block)
    return save_json_artifact(payload, final_config_path)
