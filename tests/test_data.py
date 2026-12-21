from pathlib import Path

import pytest

from src.config import ESCI_GAIN_MAP, QdrantConfig, Settings, get_settings
from src.preprocessing import (
    clean_html_text,
    compute_record_id,
    load_catalog,
    load_events,
    load_incoming_products,
    normalize_for_duplicate_check,
    verify_manifest_checksums,
    verify_uuid_contract,
)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def data_dir(settings: Settings) -> Path:
    return settings.paths.resolve_data(".")


def _require_file(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"Fichero no encontrado en {path}")
    return path


# --- 1. Integridad y contratos del manifest ---

def test_manifest_sha256_checksums(data_dir: Path) -> None:
    manifest_path = _require_file(data_dir / "manifest.json")
    results = verify_manifest_checksums(manifest_path, data_dir)
    assert results, "No se encontraron ficheros de datos/alumnado en manifest.json"
    failed = [name for name, ok in results.items() if not ok]
    assert not failed, f"Checksums SHA-256 inválidos o ficheros ausentes: {failed}"


# --- 2. Catálogo (muestra y completo) ---

def test_sample_catalog_contract(data_dir: Path) -> None:
    path = _require_file(data_dir / "catalogo_muestra.csv")
    df = load_catalog(path)

    assert len(df) == 1500
    assert df["record_id"].nunique() == 1500
    assert df["product_id"].nunique() == 1500

    ok, mismatches = verify_uuid_contract(df)
    assert ok, f"{mismatches} registros no cumplen UUIDv5(product_id)"


def test_full_catalog_contract_and_nan_brand(data_dir: Path) -> None:
    path = _require_file(data_dir / "catalogo_productos.csv.gz")
    df = load_catalog(path)

    assert len(df) == 15000
    assert df["record_id"].nunique() == 15000
    assert df["product_id"].nunique() == 15000
    assert df["active"].all()

    ok, mismatches = verify_uuid_contract(df)
    assert ok, f"{mismatches} registros no cumplen UUIDv5(product_id)"

    # Los vacíos deben ser None, nunca la cadena literal "nan"
    for col in ("title", "color", "text"):
        non_null = df[col].dropna().astype(str).str.lower()
        assert not (non_null == "nan").any(), f"Cadena literal 'nan' detectada en {col}"

    # Preservar la marca comercial real "NAN" (B088HPZYZ8)
    nan_brand_row = df.loc[df["product_id"] == "B088HPZYZ8"]
    assert len(nan_brand_row) == 1
    assert nan_brand_row.iloc[0]["brand"] == "NAN"


# --- 3. Limpieza y construcción de texto ---

def test_clean_html_text_strips_tags_and_entities() -> None:
    raw = "<p>L&aacute;mpara LED<br/>  30W  &amp;  regulable</p>"
    assert clean_html_text(raw) == "Lámpara LED 30W & regulable"
    assert clean_html_text(None) == ""


def test_normalize_for_duplicate_check() -> None:
    title = "Interruptor Wi-Fi Modelo MSS710 - distribuido por meross"
    assert normalize_for_duplicate_check(title) == "interruptor wi-fi modelo mss710"


# --- 4. Eventos y altas (duplicados) ---

def test_events_contract(data_dir: Path) -> None:
    path = _require_file(data_dir / "eventos_catalogo.csv")
    ev = load_events(path)

    assert len(ev) == 24
    assert list(ev["sequence"]) == list(range(1, 25))
    assert ev["record_id"].nunique() == 24

    counts = ev["operation"].value_counts().to_dict()
    assert counts == {"UPSERT": 16, "DELETE": 8}
    assert (ev.loc[ev["operation"] == "DELETE", "active"] == False).all()  # noqa: E712

    ok, mismatches = verify_uuid_contract(ev)
    assert ok, f"{mismatches} eventos no cumplen UUIDv5(product_id)"


def test_incoming_products_contract(data_dir: Path) -> None:
    dev_path = _require_file(data_dir / "altas_desarrollo.csv")
    eval_path = _require_file(data_dir / "altas_evaluacion.csv")

    dev = load_incoming_products(dev_path)
    eva = load_incoming_products(eval_path)

    assert len(dev) == 14
    assert len(eva) == 14
    assert dev["is_duplicate"].value_counts().to_dict() == {True: 7, False: 7}
    assert dev.loc[dev["is_duplicate"], "reference_product_id"].notna().all()
    assert dev.loc[~dev["is_duplicate"], "reference_product_id"].isna().all()


# --- 5. Configuración y seguridad operativa ---

def test_config_contracts_and_safety_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert dict(ESCI_GAIN_MAP) == {"E": 3, "S": 2, "C": 1, "I": 0}
    assert compute_record_id("B0818K237B") == "000bd6e8-a995-56d0-ba03-559885ccef39"

    monkeypatch.delenv("ALLOW_DESTRUCTIVE_CLEANUP", raising=False)
    cfg = QdrantConfig()
    assert cfg.allow_destructive_cleanup is False

    with pytest.raises(ValueError, match="debe empezar por"):
        QdrantConfig(collection_catalog="otra_coleccion_peligrosa")
