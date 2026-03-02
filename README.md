#Production ML Inference Service
###Overview

This project demonstrates a production-oriented machine learning inference microservice built with FastAPI.

Unlike notebook-based ML prototypes, this service focuses on deployment readiness, observability, runtime configurability, and reproducible execution using Docker.

###Key Features
-REST-based prediction endpoint (/predict)
-Health check endpoint (/health)
-Runtime configuration endpoint (/params)
-Prometheus-compatible metrics endpoint (/metrics)
-Structured JSON logging
-Dockerized deployment

###Architectural Decisions
-FastAPI for lightweight, async-first inference serving.
-Pydantic schemas for strict request validation and predictable API contracts.
-Prometheus telemetry for latency and request monitoring.
-Runtime parameter tuning to allow threshold changes without redeployment.
-Docker containerization to eliminate environment drift.

###Observability
The service exposes:
-http_requests_total
-http_request_latency_seconds
-model_inference_latency_seconds

These metrics simulate real-world ML monitoring practices.

####Why This Matters

Most ML projects stop at model training.
This project demonstrates how models are operationalized in production systems, including monitoring, configuration management, and environment isolation.

# Production ML Inference Service (FastAPI + Prometheus + Docker)

A minimal, production-style ML inference microservice:
- `/predict` for inference
- `/params` for runtime tuning (no restart)
- `/metrics` Prometheus metrics
- `/health` health check
- Dockerized for portable deployment

## Quickstart (Local)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python scripts/train_dummy_model.py
uvicorn app.main:app --reload