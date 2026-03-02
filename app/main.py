from __future__ import annotations

import time
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pythonjsonlogger import jsonlogger
import logging

from app.schemas import PredictRequest, PredictResponse
from app.config import RUNTIME_PARAMS, RuntimeParams
from app.model import load_model_bundle
from app.telemetry import REQUESTS, LATENCY, INFERENCE, MODEL_LOADED, Timer, metrics_endpoint

logger = logging.getLogger("ml_service")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(message)s"))
logger.handlers = [handler]

app = FastAPI(title="Production ML Inference Service", version="0.1.0")

bundle = load_model_bundle()
MODEL_LOADED.set(1)

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    path = request.url.path
    method = request.method
    with Timer() as t:
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            LATENCY.labels(path=path, method=method).observe(getattr(t, "dt", 0.0))

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    REQUESTS.labels(path=request.url.path, method=request.method, status="500").inc()
    logger.exception("unhandled_exception", extra={"path": request.url.path, "method": request.method})
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})

@app.get("/health")
def health():
    REQUESTS.labels(path="/health", method="GET", status="200").inc()
    return {"status": "ok", "model_loaded": True, "model_version": bundle.version}

@app.get("/metrics")
def metrics():
    REQUESTS.labels(path="/metrics", method="GET", status="200").inc()
    return metrics_endpoint()

@app.get("/params")
def get_params():
    REQUESTS.labels(path="/params", method="GET", status="200").inc()
    return RUNTIME_PARAMS.model_dump()

@app.post("/params")
def set_params(params: RuntimeParams):
    global RUNTIME_PARAMS
    RUNTIME_PARAMS = params
    REQUESTS.labels(path="/params", method="POST", status="200").inc()
    logger.info("params_updated", extra=RUNTIME_PARAMS.model_dump())
    return {"ok": True, "params": RUNTIME_PARAMS.model_dump()}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()

    if len(req.features) > 4096:
        REQUESTS.labels(path="/predict", method="POST", status="413").inc()
        raise HTTPException(status_code=413, detail="Too many features")

    x = np.asarray(req.features, dtype=float).reshape(1, -1)

    with Timer() as infer_t:
        probs = bundle.model.predict_proba(x)
    INFERENCE.observe(getattr(infer_t, "dt", 0.0))

    score = float(probs[0, 1])
    label = "positive" if score >= RUNTIME_PARAMS.threshold else "negative"

    dt_ms = (time.perf_counter() - t0) * 1000.0

    REQUESTS.labels(path="/predict", method="POST", status="200").inc()
    logger.info(
        "prediction",
        extra={
            "request_id": req.request_id,
            "score": score,
            "label": label,
            "threshold": RUNTIME_PARAMS.threshold,
            "model_version": bundle.version,
            "inference_time_ms": dt_ms,
        },
    )

    return PredictResponse(
        request_id=req.request_id,
        label=label,
        score=score,
        threshold=RUNTIME_PARAMS.threshold,
        model_version=bundle.version,
        inference_time_ms=dt_ms,
    )