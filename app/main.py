from fastapi import FastAPI, HTTPException
from typing import Optional, Dict
from .services.data_service import get_row
from .services.rag_service import analyze_risk_with_rag
from .services.ml_interpret import get_top_ml_drivers
from .services.risk_utils import get_risk_bucket
import logging
import time

from .logging_config import configure_logging

from .services.ml_service import (
    get_feature_names,
    predict_proba_and_label,
    predict_from_dataframe_row
)
from .schemas import (
    MLPredictRequest,
    MLPredictResponse,
    RAGAnalyzeRequest,
    RAGAnalyzeResponse,
    CompanyAnalyzeResponse
)

configure_logging()
app = FastAPI(
    title="Credit Risk ML + SEC RAG API",
    description="Predict bankruptcy risk and generate RAG-based SEC risk analysis.",
    version="0.2.0",
)
logger = logging.getLogger("app")
@app.middleware("http")
async def log_requests(request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000

    logger.info(
        "path=%s method=%s status=%s duration_ms=%.2f",
        request.url.path,
        request.method,
        response.status_code,
        duration_ms,
    )
    return response


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/features")
def list_features():
    """
    Return the ordered list of feature names expected by the model.
    Useful for clients to know what to send to /predict-ml.
    """
    return {"feature_names": get_feature_names()}


@app.post("/predict-ml", response_model=MLPredictResponse)
def predict_ml(request: MLPredictRequest):
    """
    Predict bankruptcy probability and class label from raw features.
    """
    try:
        proba, label = predict_proba_and_label(request.features)
    except ValueError as e:
        # Raised when some features are missing
        raise HTTPException(status_code=400, detail=str(e))

    return MLPredictResponse(probability=proba, label=label)
@app.get("/predict-sample")
def predict_sample(index: int = 0):
    """
    Predict bankruptcy risk using a sample row from the dataset.
    Example: /predict-sample?index=0
    """
    try:
        row = get_row(index)
    except IndexError as e:
        raise HTTPException(status_code=400, detail=str(e))

    proba, label, features_used = predict_from_dataframe_row(row)

    return {
        "sample_index": index,
        "probability": proba,
        "label": label,
        "features_used": features_used
    }
@app.post("/analyze-risk", response_model=RAGAnalyzeResponse)
def analyze_risk(request: RAGAnalyzeRequest):
    logger.info(
        "analyze-risk called query=%r top_k=%d",
        request.query[:120],
        request.top_k,
    )
    result = analyze_risk_with_rag(
        query=request.query,
        top_k=request.top_k,
        ml_context=request.ml_context,
    )
    logger.info("analyze-risk completed")
    return RAGAnalyzeResponse(**result)

@app.get("/analyze-company", response_model=CompanyAnalyzeResponse)
def analyze_company(index: int = 0):
    logger.info("analyze-company called index=%d", index)

    try:
        row = get_row(index)
    except IndexError as e:
        logger.warning("analyze-company bad index=%d: %s", index, e)
        raise HTTPException(status_code=400, detail=str(e))

    prob, label, features_used = predict_from_dataframe_row(row)
    risk_bucket = get_risk_bucket(prob)
    top_drivers = get_top_ml_drivers()

    ml_context = {
        "distress_probability": prob,
        "risk_bucket": risk_bucket,
        "top_drivers": {d["feature"]: d["importance"] for d in top_drivers},
    }

    rag = analyze_risk_with_rag(
        query="Provide a risk assessment combining financial distress indicators and textual filing information.",
        ml_context=ml_context,
        top_k=4,
    )

    logger.info(
        "analyze-company index=%d prob=%.4f bucket=%s",
        index,
        prob,
        risk_bucket,
    )

    return CompanyAnalyzeResponse(
        company_index=index,
        distress_probability=prob,
        risk_bucket=risk_bucket,
        top_ml_drivers=top_drivers,
        rag_summary=rag["summary"],
        rag_sources=rag["sources"],
    )

