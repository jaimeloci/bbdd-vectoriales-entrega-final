# Aurum Market — Búsqueda Semántica y Control de Catálogo

Sistema de recuperación semántica, búsqueda filtrada por metadatos y detección de altas potencialmente duplicadas sobre un catálogo de 15.000 productos en español, construido con **Qdrant (SDK nativo en Docker)**, **FAISS Flat** (oráculo exacto) y **BM25** (baseline léxico).

> **Alcance:** No incluye RAG, generación de texto ni LLMs en tiempo de ejecución. Toda la recuperación y toma de decisiones se apoya en modelos de embeddings, índices vectoriales y métricas reproducibles.

---

## Estructura del proyecto

```text
bbdd-vectoriales-entrega-final/
├── data/                         # Ficheros del dataset (no versionados en Git)
├── notebooks/                    # Exploración, comparativa de modelos y análisis de errores
│   ├── 01_eda_y_baseline.ipynb
│   ├── 02_experimentos_embeddings.ipynb
│   └── 03_evaluacion_y_errores.ipynb
├── outputs/                      # Artefactos generados (resultados CSV, métricas y trazas JSON)
│   └── experiments/              # Trazas JSON reproducibles por experimento y mutaciones
├── scripts/                      # Scripts CLI reproducibles (recorrido principal)
│   ├── build_embeddings.py       # Generación cacheada y validación FAISS Flat de los 15.000 vectores
│   ├── ingest_qdrant.py          # Creación de esquema, payload indexes e ingesta idempotente
│   ├── evaluate_qdrant.py        # Evaluación integral, fidelidad ANN, latencias, filtros y entrega ciega
│   ├── evaluate_duplicates.py    # Calibración de duplicados en desarrollo y exportación ciega
│   └── apply_events.py           # Aplicación idempotente de eventos_catalogo.csv (2 pasadas)
├── src/                          # Lógica reutilizable del pipeline
│   ├── config.py                 # Variables de entorno y contratos ESCI / UUIDv5
│   ├── preprocessing.py          # Carga segura, limpieza HTML y verificación SHA-256
│   ├── lexical.py                # Baseline léxico BM25
│   ├── embeddings.py             # Generación de embeddings por lotes y normalización L2
│   ├── oracle_flat.py            # Oráculo exacto FAISS IndexFlatIP
│   ├── qdrant_store.py           # Esquema, payload indexes e ingesta idempotente (SDK nativo)
│   ├── search.py                 # Interfaz común de búsqueda global, híbrida (RRF) y filtrada por marca
│   ├── duplicates.py             # Regla calibrada de detección de altas duplicadas
│   └── evaluate.py               # Evaluación integral y exportación de artefactos
├── tests/                        # Pruebas automatizadas de contratos, filtros, mutaciones y salidas
├── docker-compose.yml            # Despliegue local persistente de Qdrant
├── pyproject.toml                # Dependencias gestionadas con uv
├── .env.example                  # Plantilla de configuración sin secretos
├── .gitignore                    # Exclusión de secretos, datos, volúmenes y cachés locales
└── README.md
```

---

## Requisitos previos

- **Python:** 3.13 (compatible con `>=3.12, <3.15`).
- **uv:** gestor de entornos y dependencias (instalación oficial).
- **Docker y Docker Compose:** para levantar Qdrant en local (`linux/amd64` y `linux/arm64` / Apple Silicon soportados de forma nativa).
- **Hardware recomendado:** ≥ 8 GB de RAM libre para codificar el catálogo completo (15.000 productos) en CPU.

---

## Instalación y preparación

1. **Clonar el repositorio y sincronizar dependencias con `uv`:**

   ```bash
   git clone https://github.com/jaimeloci/bbdd-vectoriales-entrega-final.git
   cd bbdd-vectoriales-entrega-final
   uv sync
   ```

   `uv sync` crea automáticamente `.venv` e instala las dependencias principales y de desarrollo (`pytest`, `jupyterlab`, `ruff`). No es necesario activar el entorno manualmente, ya que todos los comandos siguientes se ejecutan mediante `uv run`.

2. **Colocar los datos en `data/`:**

   Copia los ficheros proporcionados (`catalogo_productos.csv.gz`, `catalogo_muestra.csv`, `consultas_*.csv`, `relevancias_desarrollo.csv`, `eventos_catalogo.csv`, `altas_*.csv` y `manifest.json`) dentro de `data/`.

3. **Configurar variables de entorno:**

   ```bash
   cp .env.example .env
   ```

   *(En Windows PowerShell: `Copy-Item .env.example .env`)*

4. **Verificar integridad del dataset y contratos:**

   ```bash
   uv run pytest tests/test_data.py -v
   ```

---

## Variables de entorno (`.env`)

No incluir credenciales reales en el repositorio. La plantilla `.env.example` define valores seguros por defecto:

| Variable | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Host y puerto REST de Qdrant |
| `QDRANT_GRPC_PORT` | `6334` | Puerto gRPC de Qdrant |
| `QDRANT_API_KEY` | *(vacío)* | Opcional en local; obligatorio si se expone en red |
| `QDRANT_COLLECTION_PREFIX` | `aurum_market_` | Prefijo obligatorio para aislar colecciones de la actividad |
| `ALLOW_DESTRUCTIVE_CLEANUP` | `false` | Desactivado por defecto. Impide borrar colecciones accidentalmente |
| `HNSW_M` / `HNSW_EF_CONSTRUCT` | `16` / `100` | Parámetros de construcción del grafo HNSW |
| `HNSW_FULL_SCAN_THRESHOLD` | `1000` | Umbral bajo para forzar HNSW real en 15.000 productos |
| `HNSW_SEARCH_EF` | `64` | Amplitud de exploración en tiempo de consulta |
| `INDEXING_THRESHOLD_KB` | `1000` | Umbral de optimización de segmentos en Qdrant |
| `EMBEDDING_DEVICE` | `cpu` | Dispositivo de inferencia (`cpu`, `cuda`, `mps` o `auto`) |
| `EMBEDDING_MODEL` | `Snowflake/snowflake-arctic-embed-m-v2.0` | Encoder seleccionado tras la comparativa frente al baseline BM25 |
| `EMBEDDING_BATCH_SIZE` | `16` | Tamaño de lote recomendado en CPU para reducir padding en atención |
| `EMBEDDING_MAX_LENGTH` | `512` | Límite de tokens seleccionado tras la auditoría y pruebas sobre FAISS Flat |
| `FAISS_NUM_THREADS` | `1` | Presupuesto de hilos aislado en FAISS para benchmarks reproducibles |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | `1` | Silencia el aviso de symlinks de Hugging Face Hub en Windows |

---

## Flujo de ejecución (recorrido principal por terminal)

El recorrido principal para reproducir la entrega completa es lineal y no requiere ejecutar cuadernos de Jupyter.

### 1. Levantar Qdrant en local

```bash
docker compose up -d
```

Comprobar estado del servicio:

```bash
curl http://localhost:6333/healthz
```

### 2. Generar embeddings, ingerir, evaluar y validar mutaciones

```bash
# 1) Generación reproducible (y cacheada en outputs/embeddings_cache/) de los 15.000 vectores del modelo ganador + validación FAISS Flat
# Tiempo estimado en CPU: ~70–75 min la primera vez; < 5 s si reutiliza la caché .npy
uv run python scripts/build_embeddings.py

# 2) Ingesta idempotente del catálogo completo (15.000 productos) en Qdrant (crea payload indexes active y brand antes de ingerir)
# Repetir el comando mantiene exactamente 15.000 puntos sin duplicados (~11–15 s en local)
uv run python scripts/ingest_qdrant.py

# 3) Evaluación integral: métricas de desarrollo, fidelidad ANN vs. FAISS Flat, latencias p50/p95, verificación de 0 fugas en las 4 marcas filtradas y exportación de la entrega ciega (~20–30 s)
uv run python scripts/evaluate_qdrant.py

# 4) Control de altas duplicadas: calibración en desarrollo (vector_threshold=0.68) y exportación de las 14 predicciones ciegas (~20–30 s)
uv run python scripts/evaluate_duplicates.py

# 5) Prueba de mutaciones e idempotencia (24 eventos ordenados × 2 pasadas) en la colección aislada aurum_market_events (< 1 s por pasada; mantiene aurum_market_catalog intacta)
uv run python scripts/apply_events.py
```

**Artefactos generados en `outputs/`:**

- `outputs/resultados_busqueda.csv` — Top-10 (10 IDs únicos y válidos) por cada una de las 12 consultas ciegas (120 filas).
- `outputs/resultados_duplicados.csv` — Predicción, candidato (`matched_product_id` cuando es positivo) y score para las 14 altas ciegas.
- `outputs/metricas_desarrollo.json` — `ndcg_at_10`, `recall_at_10`, `mrr_at_10`, `recall_at_10_ann`, `latency_p50_ms`, `latency_p95_ms` y `filtered_brand_leaks` (regenerables en un solo comando mediante `uv run python scripts/evaluate_qdrant.py`).
- `outputs/final_config.json` — Configuración final congelada (modelo, preprocesamiento, dimensión, normalización, parámetros HNSW y regla calibrada de duplicados).
- `outputs/experiments/*.json` — Trazas JSON detalladas de cada experimento (BM25, modelos densos, Qdrant HNSW, duplicados y mutaciones en `catalog_events_aurum_market_events.json`).

### 3. Ejecutar la suite completa de tests

```bash
uv run pytest -v
```

Verifica automáticamente contratos de datos (preservación de marca `'NAN'` y checksums SHA-256), oráculo FAISS Flat, idempotencia de ingesta, prefiltrado por marca (0 fugas), control de duplicados, mutaciones y formato de los artefactos de salida.

### 4. (Opcional) Comparativa adicional en 15.000 productos y cuadernos de análisis

Para reproducir también la evaluación del modelo denso de referencia (`intfloat/multilingual-e5-small`) sobre los 15.000 productos frente al modelo ganador (~18–20 min en CPU):

```bash
uv run python scripts/build_embeddings.py --model intfloat/multilingual-e5-small --strategy clean_html --max-length 512
```

Para abrir los cuadernos de EDA, ablaciones y análisis de errores (se entregan ya ejecutados con sus tablas y gráficas):

```bash
uv run jupyter lab
```

Los cuadernos importan la lógica desde `/src` sin duplicar código. En `notebooks/02_experimentos_embeddings.ipynb`, el cribado de modelos se ejecuta sobre `catalogo_muestra.csv` (1.500 productos) y la comparativa sobre el catálogo completo reutiliza las trazas JSON de `outputs/experiments/` (`COMPUTE_MISSING_FULL15K = False` por defecto para no disparar tiempos largos de CPU por accidente; si se cambia a `True`, calcula automáticamente cualquier traza ausente).

### 5. Limpieza (opcional y desactivada por defecto)

Detener el contenedor conservando los datos del volumen:

```bash
docker compose down
```

Para eliminar también el volumen local de Qdrant (solo recursos creados por este proyecto):

```bash
docker compose down -v
```

> El borrado programático de colecciones desde Python requiere habilitar explícitamente `ALLOW_DESTRUCTIVE_CLEANUP=true` y solo actúa sobre colecciones con el prefijo `aurum_market_`.

---

## Solución de fallos previsibles

- **Qdrant no responde (`Connection refused` en puerto 6333):**  
  Verifica que Docker está arrancado y el contenedor saludable con `docker compose ps`. Si el puerto 6333 está ocupado por otro servicio, cambia `QDRANT_PORT` en `.env`.

- **Conflicto OpenMP en macOS Apple Silicon (`OMP: Error #15: Initializing libomp.dylib`):**  
  Puede ocurrir al importar `faiss` y `torch` en el mismo proceso. Ejecuta sin fijar `OMP_NUM_THREADS=1` globalmente (para no frenar PyTorch en ARM64):
  ```bash
  KMP_DUPLICATE_LIB_OK=TRUE uv run python scripts/evaluate_qdrant.py
  ```

- **Error de memoria durante la codificación de los 15.000 productos:**  
  Reduce `EMBEDDING_BATCH_SIZE` en `.env` (por ejemplo, de `16` a `8`).

- **Fallo en `test_manifest_sha256_checksums`:**  
  Asegúrate de haber colocado todos los ficheros originales y `manifest.json` directamente en `data/` sin haberlos re-guardado ni editado manualmente.

- **Limpieza bloqueada por seguridad:**  
  Si necesitas recrear una colección desde cero, establece temporalmente `ALLOW_DESTRUCTIVE_CLEANUP=true` en la ejecución; nunca lo dejes activado por defecto en `.env`.

---

## Atribución de datos

El catálogo y los juicios de relevancia ESCI derivan del **Shopping Queries Dataset** de Amazon Science (Reddy et al., 2022, [arXiv:2206.06588](https://arxiv.org/abs/2206.06588)), distribuido bajo licencia **Apache-2.0**.