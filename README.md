# RailOps + Gemma 4: Real-Time Train ETA Forecasting & Human-in-the-Loop Dispatching

A full-stack railway operations, dynamic ETA forecasting, and AI-assisted dispatch platform for the **Delhi–Mumbai Western Trunk Corridor** of Indian Railways. Built for **Smart India Hackathon (SIH26028, Ministry of Railways)** and the **Build with Gemma 4 Hackathon**.

RailOps pairs deterministic physics/simulation engines and probabilistic ML models with **Google Gemma 4** open-weight models (`gemma-4-31b-it` and `gemma-4-26b-a4b-it`) to support junction conflict triage, counterfactual "what-if" analysis, rulebook-grounded dispatch recommendations, multimodal control-room image parsing, bilingual passenger advisories, and automated shift/incident reporting.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.2-3178C6?logo=typescript&logoColor=white)
![Gemma 4](https://img.shields.io/badge/Gemma%204-Open%20Weights-4285F4)

---

## Table of Contents

- [Core Design Principle](#core-design-principle)
- [System Architecture](#system-architecture)
- [Key Capabilities](#key-capabilities)
  - [1. Real-Time Telemetry, Filtering & Corridor Simulation](#1-real-time-telemetry-filtering--corridor-simulation)
  - [2. Hybrid ML ETA Forecasting Pipeline](#2-hybrid-ml-eta-forecasting-pipeline)
  - [3. Gemma 4 Agentic Reasoning & Harness](#3-gemma-4-agentic-reasoning--harness)
  - [4. Rulebook Retrieval (BM25) & Safety Guardrails](#4-rulebook-retrieval-bm25--safety-guardrails)
  - [5. Operations Console (Frontend)](#5-operations-console-frontend)
- [ML Metrics & Dataset Provenance](#ml-metrics--dataset-provenance)
- [Agent Evaluation Suite & Methodology Notes](#agent-evaluation-suite--methodology-notes)
- [API Surface Reference](#api-surface-reference)
- [Repository Structure](#repository-structure)
- [Quickstart & Setup](#quickstart--setup)
- [Verification & Tests](#verification--tests)
- [Safety, Known Limitations & Next Steps](#safety-known-limitations--next-steps)

---

## Core Design Principle

> **The model reasons, selects tools, and explains. The simulation and ML engines compute. A human controller approves.**

Rather than asking an LLM to estimate arrival times or passenger-minute impacts from raw text, RailOps delegates all quantitative computations to deterministic Python engines (`CounterfactualSimulator`, `CorridorConflictEngine`, `MonteCarloETASimulator`, `ETAPredictor`). Outputs pass through post-generation validators (`NumberValidator`, `SchemaValidator`, `EntityValidator`, `InjectionDefense`) and remain in a `PENDING` state until explicitly approved, edited, or rejected by a Section Controller.

---

## System Architecture

```mermaid
flowchart TD
    UI["React + TypeScript Operations Console (Vite :3000)"]
    CTRL["Section Controller (Approve / Edit / Reject)"]
    API["FastAPI Backend + WebSocket /ws/live (:8000)"]

    subgraph AGENT["Gemma 4 Reasoning & Safety Layer"]
        HARNESS["GemmaHarness (Retries, Circuit Breaker, Cache, Fallback)"]
        MODELS["gemma-4-31b-it (Dispatch) & gemma-4-26b-a4b-it (Chat, Vision, Advisories)"]
        GUARD["Guardrails: Number, Schema, Entity & Injection Validators"]
        BM25["RulebookEngine (BM25 over 20 IR Operating Rules)"]
    end

    TOOLS["12 Typed Agent Tool Wrappers (backend/app/agent/tools.py)"]

    subgraph ENGINES["Deterministic Railway & ML Engines"]
        SIM["SimulationOrchestrator & CounterfactualSimulator"]
        CONF["CorridorConflictEngine & DelayPropagationEngine"]
        ML["ETAPredictor (GBR + Hybrid TGNN/GBDT + Quantiles P10/P50/P90)"]
        FILT["Kalman1DFilter, CUSUMChangePointDetector & AnomalyDetector"]
        MC["MonteCarloETASimulator & RailwayNetworkGraph"]
    end

    DB["SQLite (default) / PostGIS (Docker): 5 Persistent Tables"]

    CTRL --> UI
    UI <-->|"REST / WebSocket"| API
    API --> HARNESS
    HARNESS --> MODELS
    MODELS <--> TOOLS
    MODELS --> GUARD
    TOOLS --> BM25
    TOOLS --> SIM
    TOOLS --> CONF
    TOOLS --> ML
    SIM --> FILT
    SIM --> MC
    API --> SIM
    HARNESS --> DB
    API --> DB
```

**Persistent Database Tables** ([`backend/app/db/models.py`](backend/app/db/models.py)):
- `historical_train_runs` — normalized historical/telemetry run records across corridor trains
- `collection_jobs` — resumable data ingestion job state and progress tracking
- `agent_runs` — full audit log of prompts, tool calls/results, outputs, latency, tokens, and source (`gemma` vs `fallback`)
- `agent_cache` — SHA-256 keyed response cache for repeatable queries and quota protection
- `agent_decisions` — human-in-the-loop order sign-off ledger (`PENDING`, `APPROVED`, `REJECTED`, controller ID, edits, notes)

---

## Key Capabilities

### 1. Real-Time Telemetry, Filtering & Corridor Simulation
- **`SimulationOrchestrator`** ([`backend/app/simulation/orchestrator.py`](backend/app/simulation/orchestrator.py)): Tick-driven corridor simulation (`1 real sec = 5 sim min` by default) broadcasting live state over `/ws/live`.
- **Signal Filtering & Change Detection** ([`backend/app/filters/`](backend/app/filters/)): `Kalman1DFilter` / `TrainTelemetryFilter` for GPS noise reduction, `CUSUMChangePointDetector` for sustained speed-drop/delay-regime shifts, and `AnomalyDetector` for outlier telemetry.
- **Network Analytics**: `RailwayNetworkGraph` (NetworkX), `CorridorConflictEngine` (converging junction bottlenecks), `DelayPropagationEngine` / `CascadingDelayEngine`, `CounterfactualSimulator` (non-destructive `HOLD` / `PRIORITIZE` / `SPEED_RESTRICT` simulation), and `MonteCarloETASimulator`.
- **Incident Injection**: `IncidentEventSimulator`, `COASimulator`, and `RTISSimulator` support live disruption drills via `/api/v1/events/inject`.

### 2. Hybrid ML ETA Forecasting Pipeline
Located in [`backend/app/ml/`](backend/app/ml/):
- **Feature Engineering** (`FeatureEngineer`): 15 tabular and historical features including `departure_delay_minutes`, `arrival_delay_minutes`, `same_weekday_historical_delay`, `delay_delta_vs_previous`, `section_historical_median_time`, `section_historical_std_dev`, `chain_delay_recovery_rate`, `calendar_date_anomaly_delay`, and `weather_penalty`.
- **Models & Pretraining**: Gradient Boosting Regressor (`ETAModelTrainer`), Linear Regression baseline, `TemporalGraphNN` / `HybridETAPredictorEngine` with `SelfSupervisedPhysicsPretrainer`, plus `OnlineSectionUpdater` with `HardExampleReplayBuffer`.
- **Probabilistic Output**: Produces point ETA along with `P10 / P50 / P90` quantile bounds, pinball loss, CRPS score, and confidence metrics.
- **Explainability** (`ETAExplainer` in [`backend/app/explainability/explainer.py`](backend/app/explainability/explainer.py)): Combines feature importance weights and uncertainty bounds with Gemma-powered narratives and deterministic fallback.

### 3. Gemma 4 Agentic Reasoning & Harness
- **Pluggable Model Harness** ([`backend/app/agent/harness.py`](backend/app/agent/harness.py)): `GemmaHarness` supports **`gemini_api`** (default via `google-genai`) and optional local **`ollama`**. Includes exponential backoff, a sliding-interval `RateLimiter`, a `CircuitBreaker`, SQLite caching (`agent_cache`), structured `agent_runs` logging, automatic fallback from `gemma-4-31b-it` to `gemma-4-26b-a4b-it`, and deterministic local fallback when offline or rate-limited.
- **10 Registered Skills + Multimodal Visual Analyst** (11 capabilities total):
  - Registered in `SKILLS_REGISTRY` ([`backend/app/agent/skills.py`](backend/app/agent/skills.py)): `conflict_triage`, `dispatch_planner`, `explainer`, `chat`, `rule_advisor`, `passenger_advisory`, `shift_handover`, `post_incident`, `prediction_critic`, and `scenario_generator`.
  - Standalone multimodal module: **`VisualAnalyst`** ([`backend/app/agent/vision.py`](backend/app/agent/vision.py)) validates uploaded PNG/JPEG/WebP screenshots (max 10 MB via Pillow), checks prompts for injection, and extracts structured trains, signals, and block occupancy with mandatory human confirmation.
- **12 Typed Simulation Tools** ([`backend/app/agent/tools.py`](backend/app/agent/tools.py)):
  `get_active_alerts`, `get_train_state`, `query_conflicts`, `check_platform_headway`, `get_prediction_details`, `get_feature_importance`, `get_propagation_graph`, `get_event_log`, `get_history`, `get_network_topology`, `search_rulebook`, and `run_counterfactual`.

### 4. Rulebook Retrieval (BM25) & Safety Guardrails
- **Rulebook Engine** ([`backend/app/agent/rulebook.py`](backend/app/agent/rulebook.py)): Indexes **20 Indian Railways operating rule summaries** across 4 markdown files in [`knowledge/`](knowledge/) using `rank-bm25`:
  - `precedence_rules.md` (`PREC-01` – `PREC-05`)
  - `signaling_headway_rules.md` (`HEAD-01` – `HEAD-05`)
  - `loop_and_junction_rules.md` (`LOOP-01` – `LOOP-05`)
  - `speed_and_safety_rules.md` (`SPED-01` – `SPED-05`)
- **Validation & Defense** ([`backend/app/agent/guardrails.py`](backend/app/agent/guardrails.py)):
  - `NumberValidator` — checks numeric tokens in generated text against numbers returned by the run's tool trace (with configurable tolerance and exempt constants such as years and train IDs).
  - `SchemaValidator` — parses and validates strict JSON outputs (stripping markdown fences when needed).
  - `EntityValidator` — verifies referenced station codes and train IDs against the corridor set.
  - `InjectionDefense` — inspects user prompts and untrusted inputs before invoking models.
- **Human-in-the-Loop Sign-Off**: Every AI output carries `DISCLAIMER_TEXT = "AI-generated, controller must verify"`; operating orders require explicit approval via `/api/v1/agent/decisions/{decision_id}/approve` or `/reject`.

### 5. Operations Console (Frontend)
Built with React 18, TypeScript, Vite, Leaflet, Recharts, and Lucide icons ([`frontend/src/`](frontend/src/)):
- **Corridor Intelligence & Dispatch**: `DispatcherCopilot`, `AgentTrace` (tool-call accordion), `ChatConsole` (multi-turn control chat), `AdvisoryPanel` (English & Hindi Devanagari passenger advisories), `VisionAnalysisModal` (screenshot/diagram parser).
- **Analytics & Live Map**: `OperatorView`, `RailwayMap` (Leaflet), `JunctionRiskView`, `DelayPropagationView`, `WhatIfLabView` / `CounterfactualLabModal`, `ForecastView`, `MonteCarloChart`, `WhereIsMyTrainView`, `HistoricalDataDashboard`, and `MLStudioView`.

---

## ML Metrics & Dataset Provenance

Reported directly from [`backend/models/model_metadata.json`](backend/models/model_metadata.json) (active version **`v076`**, training window `2024-01-01` to `2024-07-27`, `dataset_size`: `143,901`):

### Model Comparison (Validation Set)

| Model | MAE (min) | RMSE (min) | Within 5 min | Within 10 min | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Gradient Boosting (`gbr_model`)** | **1.55** | **5.34** | **92.5%** | **97.1%** | CRPS: `2.455`, MedAE: `0.02` min |
| Linear Regression (`linear_regression`) | 1.90 | 5.45 | — | — | Linear baseline |
| Hybrid TGNN + GBDT (`hybrid_tgnn_gbdt`) | 2.57 | 6.96 | — | — | Self-supervised physics pretraining |
| Naive Timetable Baseline | 3.21 | 9.48 | 86.0% | 90.9% | Static schedule reference |

*(Pinball losses on `v076`: P10 `2.395`, P50 `0.775`, P90 `0.513`. An earlier section-level GBR cache in [`backend/model_cache/model_metrics.json`](backend/model_cache/model_metrics.json) trained on `5,142` samples recorded MAE `2.22` min vs naive `2.86` min.)*

### Top Engineered Feature Importances (`v076`)

| Feature | Importance |
| :--- | :---: |
| `departure_delay_minutes` | `0.5279` |
| `arrival_delay_minutes` | `0.3026` |
| `same_weekday_historical_delay` | `0.0701` |
| `delay_delta_vs_previous` | `0.0547` |
| `section_historical_median_time` | `0.0216` |
| `chain_delay_recovery_rate` | `0.0145` |

### Dataset Provenance Disclosure

From `data_provenance` in `model_metadata.json` (`148,554` total rows across 10 trains: `12302`, `12626`, `12926`, `12951`, `12952`, `12954`, `15279`, `15484`, `63386`, `63388`):

| Source Tag | Row Count | Share |
| :--- | :---: | :---: |
| `mock_synthetic_historical` | 95,177 | 64.1% |
| `where_is_my_train_synthetic_fallback` | 44,843 | 30.2% |
| `where_is_my_train_railradar` (real API) | 8,473 | 5.7% |
| `live_telemetry_synced` | 61 | <0.1% |

> **Transparency Note:** The vast majority of historical training rows (~94.3%) are synthetic or fallback-generated to preserve coverage across schedules when live API credentials are unavailable. Real API ingestion is supported via `WHERE_IS_MY_TRAIN_*` configuration in `.env` and CSV/JSON import endpoints under `/api/v1/data/`.

---

## Agent Evaluation Suite & Methodology Notes

The repository includes **30 structured disruption scenarios** in [`eval/scenarios/`](eval/scenarios/) covering 5 categories:
- `single_junction_conflict` (8)
- `multi_train_cascade` (7)
- `platform_congestion` (6)
- `weather_fog_restriction` (5)
- `sensor_dropout` (4)

Summary artifacts generated by [`eval/run_eval.py`](eval/run_eval.py) are stored in [`eval/RESULTS.md`](eval/RESULTS.md):

| Metric (`eval/RESULTS.md`) | Recorded Value | Context / How It Was Measured |
| :--- | :---: | :--- |
| Live agent runs (`scenario_01`, `scenario_02`) | 2 / 30 | Full `agent.run_dispatch()` loop, 4 tool calls each, `NumberValidator`: **PASS** (2/2), latencies `22.1 s` and `64.6 s` |
| Deterministic harness runs (`scenario_03`–`scenario_30`) | 28 / 30 | Called real `dispatch_tool("run_counterfactual", ...)` twice per scenario, paired with a templated order draft |
| Recorded tool-call success rate | 95.3% | Across all 64 recorded tool calls |
| Recorded rule-citation validity rate | 98.3% | Verified against the 20 BM25 rulebook IDs (`PREC-*`, `HEAD-*`, etc.) |
| Recorded 1st-try numerical grounding (all 30) | 26.7% | 8 / 30 passed; 22 failures occur in templated drafts (see caveat below) |
| Recorded passenger-min saved vs FIFO / Priority | +881.3 m / +488.0 m | Computed against static synthetic baselines defined in `eval/run_eval.py` |
| Recorded latency P50 / P95 | 57.6 ms / 22,128.2 ms | P50 reflects fast deterministic runs; P95 reflects live LLM calls |

> **Important Evaluation Caveat:** In [`eval/run_eval.py`](eval/run_eval.py#L102-L143), only the first two scenarios (`idx <= 2`) invoke the live Gemma API to protect free-tier rate limits. Scenarios 3–30 invoke real counterfactual simulation tools but wrap them in a templated recommendation string labeled `"source": "gemma"` with a simulated latency (`45.0 + (idx % 7) * 4.2` ms) and fixed `tokens: 210`. Because that template inserts numbers like `7-minute block headway` and sequential order IDs not present in the tool trace, `NumberValidator` correctly flags scenarios 3–30 as failing 1st-try grounding (pulling the headline score down to 26.7%, even though both live runs passed). Running all 30 scenarios end-to-end against live Gemma with an automated retry-on-validation-failure loop is listed in [Next Steps](#safety-known-limitations--next-steps).

---

## API Surface Reference

Interactive OpenAPI/Swagger documentation is served at `http://127.0.0.1:8000/docs` when the backend is running.

| Prefix | Representative Endpoints | Purpose |
| :--- | :--- | :--- |
| `/api/v1/agent` | `GET /health`, `POST /dispatch`, `POST /chat`, `POST /explain`, `POST /vision`, `POST /advisory`, `POST /report`, `POST /scenario`, `GET /runs/{run_id}`, `GET /decisions`, `POST /decisions/{id}/approve`, `POST /decisions/{id}/reject` | Gemma 4 reasoning, vision, advisories, reports, audit traces, controller sign-off |
| `/api/v1/corridor` | `GET /health`, `GET /train/{id}/eta-comparison`, `GET /junctions/conflicts`, `GET /propagation`, `POST /counterfactual`, `POST /sync-train` | Corridor analytics, junction risk, delay propagation, what-if runs |
| `/api/v1/counterfactual` | `POST /simulate` | Standalone counterfactual simulation |
| `/api/v1/trains` | `GET /`, `GET /{id}`, `GET /{id}/eta`, `GET /{id}/route` | Live train state, dynamic ETA quantiles, station routes |
| `/api/v1/simulation` | `POST /start`, `POST /pause`, `POST /reset`, `POST /speed`, `POST /demo_step` | Simulation clock and playback control |
| `/api/v1/events` | `POST /inject`, `POST /clear`, `GET /coa` | Track incident injection and COA event feed |
| `/api/v1/network` | `GET /state` | Graph topology and corridor state |
| `/api/v1/data` | `GET /source/status`, `POST /source/test`, `POST /collect/start`, `POST /collect/synthetic`, `POST /collect/pause/{job_id}`, `POST /collect/resume/{job_id}`, `GET /jobs`, `GET /stats`, `POST /import/json`, `POST /import/csv` | Historical ingestion, synthetic generation, CSV/JSON import |
| `/api/v1/ml` & `/model` | `POST /ml/train`, `POST /ml/retrain`, `GET /ml/metadata`, `GET /model/metrics`, `GET /ml/model/active`, `GET /ml/model/feature-importance`, `GET /ml/model/history` | Model training, versioning, and diagnostics |
| `/api/v1` | `GET /system/health`, `GET /analytics/section-delays` | System health and section-level delay stats |
| WebSocket | `WS /ws/live` | Real-time state broadcast loop (1 Hz tick) |

---

## Repository Structure

```text
Train_delaytion_prediction/
├── backend/
│   ├── app/
│   │   ├── adapters/           # COA, RTIS, weather, and historical data adapters
│   │   ├── agent/              # GemmaHarness, dispatcher_agent, tools, skills, guardrails,
│   │   │                       # rulebook (BM25), chat, vision, advisories, reports, scenarios
│   │   ├── analytics/          # CorridorConflictEngine
│   │   ├── api/                # FastAPI routers (11 REST modules + WebSocket)
│   │   ├── db/                 # SQLAlchemy engine, init_db, 5 ORM models
│   │   ├── explainability/     # ETAExplainer
│   │   ├── filters/            # Kalman1DFilter, CUSUMChangePointDetector, AnomalyDetector
│   │   ├── graph/              # RailwayNetworkGraph
│   │   ├── ml/                 # FeatureEngineer, TemporalGraphNN, trainer, predictor, online updater
│   │   ├── monte_carlo/        # MonteCarloETASimulator
│   │   ├── propagation/        # DelayPropagationEngine / CascadingDelayEngine
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── services/           # ResumableHistoricalCollector, normalizer, quality checker
│   │   └── simulation/         # SimulationOrchestrator, CounterfactualSimulator, event/COA/RTIS sims
│   ├── model_cache/            # Cached section-level GBR model & metrics JSON
│   ├── models/                 # Versioned TGNN weights, metadata, temporal profiles
│   ├── scripts/                # Archive/raw ingestion and corridor verification scripts
│   ├── tests/                  # Phase 3–10 verification test scripts
│   ├── Dockerfile
│   ├── requirements.txt
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── components/         # Dashboards, modals, MLStudioView, WhereIsMyTrainView, etc.
│   │   │   └── corridor/       # DispatcherCopilot, AgentTrace, ChatConsole, AdvisoryPanel,
│   │   │                       # VisionAnalysisModal, OperatorView, JunctionRiskView, WhatIfLabView
│   │   ├── map/                # RailwayMap (Leaflet)
│   │   ├── services/           # REST API & WebSocket clients
│   │   └── types/              # TypeScript interfaces
│   ├── Dockerfile
│   ├── package.json
│   └── vite.config.ts
├── knowledge/                  # 4 IR operating rule markdown files (20 BM25-indexed rules)
├── eval/
│   ├── scenarios/              # 30 JSON disruption benchmark scenarios
│   ├── generate_scenarios.py
│   ├── run_eval.py
│   └── RESULTS.md
├── docs/
│   └── AUDIT.md                # Phase 0 backend audit
├── .env.example                # Historical API & DB environment template
├── docker-compose.yml          # Backend + Frontend + PostGIS 15 stack
├── PROJECT_ARCHITECTURE_AND_WORKFLOWS.md
├── SPEC_GEMMA_UPGRADE.md
├── start_app.bat
└── start_app.ps1
```

---

## Quickstart & Setup

### Prerequisites
- **Python** 3.10+ (3.11 recommended)
- **Node.js** 18+ (20 LTS recommended)
- **Optional:** A Gemini API key from [Google AI Studio](https://aistudio.google.com/) (the app runs fully offline with deterministic fallbacks if omitted) or a local [Ollama](https://ollama.com/) instance.

### 1. Environment Variables

Create `backend/.env` (gitignored) to enable live Gemma 4 inference:

```env
GEMINI_API_KEY="your-google-ai-studio-api-key"
GEMMA_BACKEND="gemini_api"   # Use "ollama" for local Ollama backend
DATABASE_URL="sqlite:///./railway_eta.db"
```

For optional external live/historical train API ingestion, copy `.env.example` to `.env` and fill in the `WHERE_IS_MY_TRAIN_*` fields. Leaving them blank automatically falls back to the mock/synthetic adapter.

### 2. One-Command Startup (Windows)

```powershell
.\start_app.ps1
```

> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` first.

### 3. Manual Startup (Windows / macOS / Linux)

**Backend (FastAPI — `http://127.0.0.1:8000`):**

```bash
cd backend
python -m venv venv
# Windows: .\venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
python -c "from app.db.init_db import init_db; init_db()"
python run.py
```

**Frontend (React + Vite — `http://localhost:3000`):**

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api` and `/ws` requests directly to `http://127.0.0.1:8000` (see [`frontend/vite.config.ts`](frontend/vite.config.ts)).

### 4. Docker Compose (with PostGIS)

```bash
docker compose up --build
```

Starts `backend` (`:8000`), `frontend` (`:3000`), and `db` (`postgis/postgis:15-3.3` on `:5432`).

### Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| `sqlite3.OperationalError: no such table` | Run `python -c "from app.db.init_db import init_db; init_db()"` inside `backend/` |
| Port `8000` or `3000` already in use | Free the port (`npx kill-port 8000 3000` on Windows, or `lsof -ti:8000,3000 \| xargs kill -9` on macOS/Linux) |
| Gemini API `500`/`503` or quota errors | `GemmaHarness` trips its circuit breaker and gracefully returns `"source": "fallback"` using local deterministic engines |
| `npm run dev` / Vite module error | Run `npm cache clean --force && npm install` inside `frontend/` |

---

## Verification & Tests

Run the phase test scripts and benchmark harness from `backend/`:

```bash
cd backend
python tests/test_phase3.py    # Dispatcher agent reasoning loop
python tests/test_phase4.py    # Grounded ETA explainer & fallback
python tests/test_phase5.py    # Guardrails (Number, Schema, Entity, Injection)
python tests/test_phase6.py    # BM25 rulebook retrieval & citation validation
python tests/test_phase7.py    # Multi-turn control-room chat
python tests/test_phase8.py    # Multimodal visual analyst
python tests/test_phase9.py    # Bilingual passenger advisories (EN/HI)
python tests/test_phase10.py   # Shift handover & post-incident reports

# Run the 30-scenario evaluation script (regenerates eval/RESULTS.md)
python ../eval/run_eval.py
```

---

## Safety, Known Limitations & Next Steps

### Safety Controls
- **Advisory-Only Operation**: No endpoint autonomously issues live railway signals or alters operational schedules; every recommendation awaits controller sign-off.
- **Graceful Degradation**: Missing API keys or upstream outages transparently switch to deterministic local logic tagged with `"source": "fallback"`.
- **Full Auditability**: Model calls, tool arguments, tool outputs, token counts, latencies, and human decisions are persisted in SQLite (`agent_runs`, `agent_decisions`).

### Known Limitations & Planned Improvements
- **Full Live Evaluation**: Extend [`eval/run_eval.py`](eval/run_eval.py) to run all 30 scenarios end-to-end against live Gemma 4 (separating live LLM metrics from deterministic harness runs and removing hardcoded template numbers).
- **Dynamic Feature Importance Tooling**: Wire `get_feature_importance()` in [`backend/app/agent/tools.py`](backend/app/agent/tools.py) directly to the active artifact's `feature_importances` in `model_metadata.json` instead of returning static placeholder weights.
- **Expanded Real Telemetry**: Replace synthetic historical fallback rows (~94.3%) with a larger verified corpus of live running-status logs before drawing real-world deployment conclusions.
- **Vision Offline Fallback**: Add explicit `"needs_manual_entry"` messaging when `VisualAnalyst` operates in offline fallback mode.
- **License**: No `LICENSE` file is currently included in this repository; add one prior to public reuse or redistribution.
