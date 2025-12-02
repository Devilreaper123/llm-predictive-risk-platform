from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class MLPredictRequest(BaseModel):
    """
    Request body for /predict-ml.
    `features` is a mapping from feature name to numeric value.
    """
    features: Dict[str, float] = Field(
        ...,
        description="Mapping from feature name to value. All model feature names must be present."
    )


class MLPredictResponse(BaseModel):
    probability: float = Field(..., description="Predicted probability of bankruptcy (class 1).")
    label: int = Field(..., description="Predicted class label (0=non-bankrupt, 1=bankrupt).")

class RAGAnalyzeRequest(BaseModel):
    query: str = Field(..., description="Natural language risk / analysis question.")
    top_k: int = Field(4, description="Number of SEC chunks to retrieve.")
    ml_context: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional structured signals (e.g., distress probability, risk bucket, key drivers)."
    )


class RAGAnalyzeResponse(BaseModel):
    summary: str
    sources: List[Dict]

class CompanyAnalyzeResponse(BaseModel):
    company_index: int
    distress_probability: float
    risk_bucket: str
    top_ml_drivers: List[Dict]
    rag_summary: str
    rag_sources: List[Dict]
