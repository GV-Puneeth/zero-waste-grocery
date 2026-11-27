# Zero-Waste Grocery

An Agentic AI platform for grocery demand forecasting, perishables spoilage risk scoring, and automated waste-mitigation decisioning.

## Technology Stack

- **Language:** Python 3.12+
- **UI & Visualization:** Streamlit, Plotly
- **Data & Numerics:** Pandas, NumPy
- **Forecasting:** LightGBM
- **Agentic AI:** Google Gemini API (`google-genai`)
- **Persistence:** SQLite
- **Containerization:** Docker

## Project Architecture

```text
zero-waste-grocery/
├── app.py                  # Streamlit application entrypoint
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container build and runtime specification
├── .env.example            # Environment variable template
├── config/                 # Settings, environment loading, and logging setup
├── data/                   # Domain schemas, ingestion loaders, preprocessing, features
├── forecasting/            # Demand forecasting interfaces, LightGBM model, pipeline
├── risk_engine/            # Spoilage scoring, waste exposure models, risk thresholds
├── agents/                 # Gemini client, prompts, and specialized decision agents
├── orchestrator/           # End-to-end workflow state and multi-agent coordination
├── dashboard/              # Streamlit layout, views, and Plotly visualization builders
├── database/               # SQLite connection lifecycle, DDL schema, and repositories
└── evaluation/             # Forecast accuracy and business waste-reduction metrics
```

## Module Overview

- **`config/`**: Centralized typed configuration loaded from environment variables and `.env`, plus structured logging configuration.
- **`data/`**: Canonical dataclasses for products, batches, and sales alongside extensible data loaders, cleaning routines, and feature engineering interfaces.
- **`forecasting/`**: Abstract forecaster contract, LightGBM demand forecasting scaffold, and pipeline orchestration.
- **`risk_engine/`**: Domain models and scoring contracts to estimate unsold inventory, financial exposure, and urgency alerts prior to expiration.
- **`agents/`**: Reusable Gemini API wrapper, prompt templates, and specialized agents (`InventoryAgent`, `PricingAgent`, `RedistributionAgent`).
- **`orchestrator/`**: Coordinates the daily pipeline across data ingestion, forecasting, risk scoring, multi-agent recommendations, persistence, and evaluation.
- **`dashboard/`**: Modular Streamlit UI layout, pages, and Plotly charts separated from core business logic.
- **`database/`**: SQLite connection management, schema initialization, and repository layer for storing forecasts, risk assessments, agent actions, and evaluation runs.
- **`evaluation/`**: Quantitative evaluation contracts for statistical forecast accuracy and operational waste-reduction ROI.

## Getting Started

### 1. Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, then launch the dashboard shell:

```bash
streamlit run app.py
```

### 2. Docker Setup

```bash
docker build -t zero-waste-grocery .
docker run --rm -p 8501:8501 --env-file .env zero-waste-grocery
```
