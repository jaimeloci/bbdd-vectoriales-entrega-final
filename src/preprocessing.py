import hashlib
import html
import json
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pandas as pd

from src.config import UUID5_NAMESPACE

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_DISTRIBUTOR_SUFFIX_RE = re.compile(r"\s*-\s*distribuido por\s+.+$", flags=re.IGNORECASE)

type TextStrategy = Literal["raw", "clean_html"]


def compute_record_id(product_id: str) -> str:
    """Genera el UUIDv5 determinista definido en manifest.json."""
    return str(uuid.uuid5(UUID5_NAMESPACE, str(product_id).strip()))


def _empty_to_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text != "" else None


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in {"true", "1"}:
        return True
    if raw in {"false", "0"}:
        return False
    raise ValueError(f"Valor booleano no reconocido: {value!r}")


def load_csv_safe(path: Path) -> pd.DataFrame:
    """Carga un CSV (.csv o .csv.gz) preservando literales como 'NAN'."""
    compression = "gzip" if path.suffix == ".gz" else "infer"
    return pd.read_csv(path, dtype=str, keep_default_na=False, compression=compression)


def load_catalog(path: Path) -> pd.DataFrame:
    """Carga y sanea catalogo_productos.csv.gz o catalogo_muestra.csv."""
    df = load_csv_safe(path)

    for col in ("record_id", "product_id", "title", "brand", "color", "locale", "text"):
        if col in df.columns:
            df[col] = df[col].map(_empty_to_none)

    df["catalog_version"] = df["catalog_version"].astype(int)
    df["active"] = df["active"].map(_parse_bool)
    return df


def load_events(path: Path) -> pd.DataFrame:
    """Carga eventos_catalogo.csv ordenados por sequence."""
    df = load_csv_safe(path)

    event_text_cols = (
        "event_id",
        "operation",
        "record_id",
        "product_id",
        "title",
        "brand",
        "color",
        "locale",
        "text",
    )
    for col in event_text_cols:
        if col in df.columns:
            df[col] = df[col].map(_empty_to_none)

    df["sequence"] = df["sequence"].astype(int)
    df["catalog_version"] = df["catalog_version"].astype(int)
    df["active"] = df["active"].map(_parse_bool)
    return df.sort_values("sequence", kind="mergesort").reset_index(drop=True)


def load_incoming_products(path: Path) -> pd.DataFrame:
    """Carga altas_desarrollo.csv o altas_evaluacion.csv."""
    df = load_csv_safe(path)

    for col in ("incoming_id", "title", "brand", "color", "text", "reference_product_id"):
        if col in df.columns:
            df[col] = df[col].map(_empty_to_none)

    if "is_duplicate" in df.columns:
        df["is_duplicate"] = df["is_duplicate"].map(_parse_bool)
    return df


def clean_html_text(text: str | None) -> str:
    """Elimina etiquetas HTML, decodifica entidades y colapsa espacios."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def normalize_for_duplicate_check(title: str | None) -> str:
    """Normaliza títulos entrantes quitando ruido de distribuidor y exceso de espacios."""
    cleaned = clean_html_text(title)
    cleaned = _DISTRIBUTOR_SUFFIX_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip().lower()


def build_document_text(
    row: Mapping[str, object] | pd.Series,
    strategy: TextStrategy = "clean_html",
) -> str:
    """
    Construye el texto final a codificar según la estrategia experimental.
    - raw: usa el campo `text` original tal cual (saneando None -> '').
    - clean_html: limpia etiquetas HTML y espacios sobre el campo `text`.
    """
    raw_text = row.get("text")
    text_str = str(raw_text) if raw_text is not None else ""

    if strategy == "raw":
        return text_str.strip()

    if strategy == "clean_html":
        return clean_html_text(text_str)

    raise ValueError(f"Estrategia de texto no soportada: {strategy!r}")


def verify_uuid_contract(df: pd.DataFrame) -> tuple[bool, int]:
    """Verifica que record_id coincide exactamente con UUIDv5(product_id)."""
    expected = df["product_id"].map(compute_record_id)
    mismatches = int((expected != df["record_id"]).sum())
    return mismatches == 0, mismatches


def verify_manifest_checksums(manifest_path: Path, data_dir: Path) -> dict[str, bool]:
    """Valida SHA-256 de los ficheros presentes en data_dir contra manifest.json."""
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    results: dict[str, bool] = {}
    for rel_key, expected_hash in manifest.get("files", {}).items():
        if not rel_key.startswith("datos/alumnado/"):
            continue
        filename = Path(rel_key).name
        file_path = data_dir / filename
        if not file_path.exists():
            results[filename] = False
            continue
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        results[filename] = digest == expected_hash
    return results
