from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_length=1)
    request_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

class PredictResponse(BaseModel):
    request_id: Optional[str] = None
    label: str
    score: float
    threshold: float
    model_version: str
    inference_time_ms: float