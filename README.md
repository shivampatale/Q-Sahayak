# Q-Sahayak Backend

FastAPI backend for the Intelligent Government Scheme Recommendation System (Maharashtra + Central Schemes).

## Features Implemented
- **Database:** SQLAlchemy ORM (PostgreSQL in Docker, automatic SQLite fallback locally).
- **Real Dataset:** 20 verified Central & Maharashtra schemes in `data/schemes/schemes.json`.
- **Deterministic Eligibility:** Tri-state rule engine (`likely_match`, `more_details_needed`, `criteria_unmet`) with full rule traces.
- **Quantum Ranking:** `scikit-learn` Logistic Regression preference scorer + **PennyLane 2-layer QAOA** (up to 6 qubits, 128 shots) with QUBO restriction penalties and Exact Check verification.
- **Document Intelligence:** OpenCV Q-Pixel readability/blur/glare check + PaddleOCR/regex income parser with mandatory user confirmation.
- **Grounded RAG Chat:** Local `BM25Okapi` section-aware retrieval with official source citations and English/Hindi/Marathi disclaimers.
- **Auth & Governance:** JWT registration/login, profile versioning, audit logs, and admin scheme endpoints.

## Quick Start (Local, No Docker Required)
```bash
cd services/api
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Open Swagger API docs at **http://localhost:8000/docs** (share this with the frontend developer).

## Quick Start (Docker Compose with PostgreSQL + Redis + Qdrant)
```bash
docker-compose up --build
```

## Run Tests
```bash
cd services/api
pytest
```
