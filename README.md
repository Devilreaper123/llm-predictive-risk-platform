# Credit Risk + SEC RAG Platform
<p align="center">

  <!-- Python -->
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">

  <!-- ML Models -->
  <img src="https://img.shields.io/badge/Models-LogReg%20%7C%20RF%20%7C%20GBDT-purple?logo=scikitlearn&logoColor=white" alt="Models">

  <!-- RAG -->
  <img src="https://img.shields.io/badge/RAG-FAISS%20%7C%20Embeddings%20%7C%20Chunking-9cf?logo=weaviate&logoColor=white" alt="RAG">

  <!-- Gemini -->
  <img src="https://img.shields.io/badge/LLM-Gemini%201.5%20Flash-00b2ff?logo=google&logoColor=white" alt="Gemini">

  <!-- SEC Filings -->
  <img src="https://img.shields.io/badge/Data-SEC%2010--K%20Filings-orange?logo=gov.uk&logoColor=white" alt="SEC Filings">

  <!-- FastAPI -->
  <img src="https://img.shields.io/badge/API-FastAPI%20%7C%20JSON%20Endpoints-009688?logo=fastapi&logoColor=white" alt="FastAPI">

  <!-- Docker -->
  <img src="https://img.shields.io/badge/Container-Docker%20Ready-2496ED?logo=docker&logoColor=white" alt="Docker">

  <!-- MLflow
  <img src="https://img.shields.io/badge/Tracking-MLflow-blueviolet?logo=mlflow&logoColor=white" alt="MLflow"> -->

  <!-- Explainability -->
  <img src="https://img.shields.io/badge/Explainability-Feature%20Importance%20%7C%20Top%20Drivers-green?logo=readthedocs&logoColor=white" alt="Explainability">

  <!-- Logging -->
  <img src="https://img.shields.io/badge/Logging-Structured%20%7C%20Request%20Logs-lightgrey?logo=logstash&logoColor=white" alt="Logging">

</p>

End-to-end **enterprise-style AI system** that combines:

- **Structured credit risk modeling** on the Taiwan bankruptcy dataset  
- **Unstructured SEC 10-K filings** via a RAG pipeline  
- **Gemini LLM** for narrative risk analysis  
- Production-grade **FastAPI + Docker** microservice stack  

This project is designed as a portfolio piece aligned with a **Sr AI Scientist / ML Engineer** role in financial services (e.g., CIBC, TD, RBC).

---

## 1. Project Overview

Banks need to understand **which counterparties are distressed** and **why**.

This project integrates:

1. A **binary distress model** (bankrupt vs non-bankrupt)  
2. A **RAG layer over SEC 10-K risk factors & MD&A**  
3. A **Gemini-based explainer** that ties model outputs to disclosures  
4. A **single API** that exposes this as decision support

Key capabilities:

- Predict probability of financial distress using financial ratios
- Retrieve company-level risk disclosures from recent SEC filings
- Generate a concise, explanation-oriented risk narrative
- Serve everything via FastAPI, containerized with Docker

---

## 2. Architecture

### 2.1 Data

- **Structured**:  
  - `data/data.csv` – Taiwan bankruptcy dataset (6819 rows, 96 columns)  
- **Unstructured (SEC)**:
  - Downloaded via `sec-edgar-downloader` into  
    `data/sec_filings/sec-edgar-filings/{TICKER}/10-K/.../full-submission.txt`
  - Cleaned + section-extracted risk text in  
    `data/sec_filings_extracted/*.txt`

### 2.2 Modeling (Structured)

- Models implemented:  
  - Logistic Regression  
  - Random Forest  
  - Gradient Boosting (XGBoost or similar)
- Pipeline:
  - Train / val / test split  
  - ROC-AUC, classification report, confusion matrix  
  - Threshold sweep for cost-sensitive behaviour  
- Best model is serialized to:
  - `artifacts/models/best_model.pkl`  
  - Feature names saved to: `artifacts/metadata/feature_names.json`

### 2.3 RAG (Unstructured)

- Section extraction:
  - Parse `full-submission.txt`  
  - Extract:
    - `ITEM 1A. RISK FACTORS`  
    - `ITEM 7. MANAGEMENT’S DISCUSSION AND ANALYSIS`  
  - Save combined cleaned text to  
    `data/sec_filings_extracted/{TICKER}_{ACCESSION}.txt`
- Chunking & embeddings:
  - `RecursiveCharacterTextSplitter` (chunk_size=2000, overlap=200)  
  - Embeddings: `sentence-transformers/all-MiniLM-L6-v2`  
  - Vector store: FAISS, saved under `artifacts/index/sec_faiss.index`

### 2.4 LLM Layer (Gemini)

- Model: `gemini-1.5-flash` (configurable)
- Inputs:
  - User query (e.g., “liquidity and refinancing risk”)  
  - Retrieved SEC chunks (top-k similarity)  
  - Optional ML context: distress probability, risk bucket, top drivers
- Output:
  - 3–6 bullet point risk narrative
  - References to DOC 1 / DOC 2 etc. for traceability

---

## 3. FastAPI Endpoints

Base app: `app/main.py`

- `GET /healthz`  
  - Health check.

- `GET /features`  
  - Lists ordered model feature names.

- `POST /predict-ml`  
  - Body: `{"features": {feature_name: value, ...}}`  
  - Returns: probability of bankruptcy + predicted label.

- `GET /predict-sample?index=0`  
  - Uses row `index` from `data.csv` as input.  
  - Convenience for testing end-to-end without manually typing features.

- `POST /analyze-risk`  
  - Body:
    - `query`: natural language risk question  
    - `top_k`: number of SEC chunks to retrieve  
    - `ml_context` (optional): e.g. `{"distress_probability": 0.82, "risk_bucket": "High"}`  
  - Returns:
    - `summary`: Gemini RAG answer  
    - `sources`: retrieved SEC chunks + ticker/accession metadata

- `GET /analyze-company?index=0`  
  - End-to-end:
    1. Load company row from `data.csv`  
    2. Run ML model → distress probability + risk bucket  
    3. Extract top model drivers (feature importances / coefficients)  
    4. Call RAG+Gemini with ML context  
  - Returns:
    - `distress_probability`  
    - `risk_bucket` (`Low` / `Medium` / `High`)  
    - `top_ml_drivers` (feature + importance)  
    - `rag_summary` (narrative)  
    - `rag_sources` (SEC chunks with ticker/accession)

---

## 4. Logging & Evaluation

### 4.1 Logging

- Config file: `app/logging_config.py`  
- Logs both to console and to `logs/app.log`  
- Middleware logs:
  - Path, method, status code, latency (ms)  
- Endpoints log:
  - `/analyze-risk`: query snippet, top_k  
  - `/analyze-company`: index, probability, risk bucket

This is enough for basic observability and debugging.

### 4.2 ML Evaluation

- Script: `src/ml/evaluate_full.py`
- Metrics:
  - ROC-AUC (test)  
  - Classification report  
  - Confusion matrix  
  - Threshold sweep (TP/FP/FN/TN at multiple thresholds)

### 4.3 RAG / LLM Evaluation

- Script: `src/rag/eval_rag.py`  
- Runs a fixed set of risk queries through RAG+Gemini  
- Saves outputs to: `artifacts/eval/rag_eval.jsonl`  
- Used for manual, side-by-side qualitative review.

---

## 5. Running the Project

### 5.1 Local (dev)

```bash
# 1. Install deps
pip install -r requirements.txt

# 2. Train models
python -m src.ml.train

# 3. Download SEC filings (one-time)
python -m src.rag.download_sec_filings

# 4. Extract risk / MD&A sections
python -m src.rag.extract_sections

# 5. Build FAISS index
python -m src.rag.build_index

# 6. Run API
uvicorn app.main:app --reload
