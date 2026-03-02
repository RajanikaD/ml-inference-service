# Production ML Inference Service  
**FastAPI • Prometheus • Docker • CI/CD**

A production-oriented machine learning inference microservice demonstrating how trained models are operationalized into deployable, observable, and configurable systems.

---

## Overview

This project simulates a real-world ML deployment pipeline.  
Instead of focusing on model training, it focuses on:

- Model serving architecture
- Observability and monitoring
- Runtime configuration management
- Containerized deployment
- CI-based validation

It demonstrates how ML systems transition from notebooks to production services.

---

## Architecture

The service is modularized into clearly separated layers:

- **Model Layer** – Loads serialized model artifacts
- **API Layer** – REST endpoints using FastAPI
- **Schema Layer** – Pydantic-based request/response validation
- **Config Layer** – Runtime parameter management
- **Telemetry Layer** – Prometheus metrics and latency tracking

This separation improves maintainability and production readiness.

---

## API Endpoints

| Endpoint   | Method | Purpose |
|------------|--------|----------|
| `/predict` | POST   | Perform model inference |
| `/health`  | GET    | Service health check |
| `/metrics` | GET    | Prometheus-compatible metrics |
| `/params`  | GET    | Retrieve runtime parameters |
| `/params`  | POST   | Update runtime parameters |

---

## Observability

Integrated Prometheus metrics:

- `http_requests_total`
- `http_request_latency_seconds`
- `model_inference_latency_seconds`

These metrics simulate real-world ML monitoring patterns used in production systems.

---

## Runtime Configuration

Supports dynamic updates without restarting the service:

- `threshold`
- `max_batch_size`
- `allow_unknown_fields`

This mimics real deployment environments where model behavior must adapt without downtime.

---

## Dockerized Deployment

The service is containerized using a lightweight Python base image.

Build:

```bash
docker build -t ml-inference-service .
```

Run:

```bash
docker run -p 8000:8000 ml-inference-service
```

Access:

```
http://localhost:8000/docs
```

---

## Continuous Integration

Automated testing via GitHub Actions:

- Python environment setup
- Dependency installation
- Test execution with pytest
- CI validation on push and pull requests

This ensures reproducibility and deployment safety.

---

## Why This Project Matters

Most ML portfolios stop at training models.

This project demonstrates:

- Deployment mindset
- System design awareness
- Observability integration
- Containerized environments
- CI/CD familiarity

It reflects real-world ML engineering practices beyond experimentation.

---

## Future Improvements

- Add model versioning
- Add authentication layer
- Add async batch inference
- Integrate OpenTelemetry tracing
- Add Kubernetes deployment manifests

---

## Author

Rajanika Debnath  
AI/ML Engineer
