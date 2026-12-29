# Zero-Waste Grocery

![Zero-Waste Grocery Cover](zero-waste-grocery-cover.png)

**Zero-Waste Grocery** is an AI-powered perishable inventory, demand forecasting, spoilage risk simulation, and human-supervised multi-agent decision-support platform designed for neighborhood grocery retail across **6 Mysuru stores** and **14 perishable SKUs** (`Dairy`, `Bakery`, and `Produce`).

It combines **LightGBM quantile demand forecasting (`P10` / `P50` / `P90`)**, **FEFO (First-Expired, First-Out) Monte Carlo simulation**, **five specialized Google Gemini agents**, **deterministic Python safety validators**, and a **role-isolated Light & Dark SaaS Streamlit workspace** so store managers and administrators can reduce perishable food waste while preventing empty shelves.

---

## Key Capabilities & Technical Pipeline

1. **Censored Retail Telemetry Simulator (`data/`)**
   - Simulates 24 months (`730` days) of daily store operations across 6 Mysuru grocery stores (`Mysuru Central`, `Kuvempunagar`, `Vijayanagar`, `Hebbal`, `Saraswathipuram`, `Jayalakshmipuram`) and 14 perishable products.
   - Enforces **strict ground-truth isolation**: operational POS sales (`observed_sales`) and shelf lots (`inventory_lots_observed`) reflect stockout censoring and real-world receipt/audit behavior, while `ground_truth_demand` and `ground_truth_lot_outcomes` are isolated exclusively for offline backtesting and never accessed by forecasting features, risk scoring, alerts, agents, or UI views.

2. **Probabilistic Demand Forecasting (`forecasting/`)**
   - Trains chronological **LightGBM quantile regressors** (`P10`, `P50`, `P90`) over observed sales, calendar/festival signals, Mysuru weather telemetry, price/promotion features, and rolling velocity indicators while excluding stockout-censored distortions during evaluation.
   - Generates recursive 7-day demand cones (`588` store–SKU–day rows per run) enforcing non-negativity and strict quantile monotonicity (`0 <= P10 <= P50 <= P90`).

3. **FEFO Monte Carlo Risk & Replenishment Engine (`risk_engine/`)**
   - Simulates `1,000` stochastic 7-day demand trajectories per store–SKU pair (`84` pairs) drawn from the calibrated `P10` / `P50` / `P90` forecast distributions using **FEFO lot depletion**.
   - Evaluates two paired scenarios on identical random demand draws:
     - **Without Regular Restocking (`no_replenishment`):** Measures baseline stockout probability, unmet demand, spoilage, and financial risk exposure.
     - **With Smart Policy-Aware Restocking (`policy_replenishment`):** Incorporates product reorder cycles, shelf-life constraints, and store reorder bias to quantify projected stockout and financial exposure reduction.
   - Classifies every store–SKU pair into `GREEN`, `YELLOW`, `ORANGE`, or `RED` risk tiers.

4. **Five Specialized Google Gemini Agents + Deterministic Safety Validators (`agents/`, `orchestrator/`)**
   - Powered by the official `google-genai` SDK (`GEMINI_MODEL` configurable via environment) with automatic deterministic fallback when offline or unconfigured:
     - **`DemandAgent` (`agents/demand_agent.py`):** Audits 7-day `P10` / `P50` / `P90` forecasts against trailing 14-day observed sales velocity, uncertainty spread, and recent stockout censoring.
     - **`FreshnessAgent` (`agents/freshness_agent.py`):** Evaluates active inventory batches in FEFO order across storage zones (`chilled`, `produce_cool`, `ambient`), flagging front-of-shelf rotation, near-expiry escalation, or evening food-rescue donation.
     - **`TransferAgent` (`agents/transfer_agent.py`):** Matches near-expiry surplus batches (`>= 2` days remaining, retaining a local `1.15x P50` safety buffer) from donor stores to nearby deficit Mysuru stores after deducting intra-city cold-chain/van handling costs.
     - **`MarkdownAgent` (`agents/markdown_agent.py`):** Selects optimal margin-protected, price-elasticity-aware clearance discount tiers (`10%–50%`) on post-transfer at-risk stock.
     - **`ReplenishmentAgent` (`agents/replenishment_agent.py`):** Proposes next-cycle order quantities, top-ups, reductions, or order holds using Monte Carlo stockout and spoilage probabilities capped by product shelf life.
   - **Zero-Trust LLM Arithmetic & Batch Conservation (`agents/validators.py`):** Python deterministically computes all quantities, discount tiers, discounted prices, transfer logistics costs, waste-reduction units, and INR benefit estimates—never trusting numerical values emitted by the LLM. Cross-agent batch conservation (`validate_cross_agent_batch_conservation`) guarantees combined transfer and markdown allocations for any `batch_id` never exceed `observed_remaining_qty`.

5. **Human-in-the-Loop Authorization Governance**
   - Every generated recommendation enters SQLite in `PENDING` status and **never mutates operational inventory tables automatically**.
   - Clicking **Approve** or **Reject** records human manager authorization (`APPROVED` / `REJECTED`), reviewer identity (`approved_by`), and timestamp (`reviewed_at`) in the audit log. Physical stock transfers, shelf price discounts, and supplier purchase orders still require store staff execution.

---

## Dashboard Pages (7 Role-Aware Views)

1. **Overview:** Store health snapshot, 4 top KPI cards, active alerts summary strip, **Today's Priority** (`PENDING`-only recommendations), and store/category shelf-health charts. Admin users can switch seamlessly between **All 6 Mysuru Stores** and any single store.
2. **Alerts & Notifications:** Real-time, deduplicated plain-language notifications across four categories—**Low Inventory**, **Excess Inventory**, **Near-Expiry Products**, and **Increasing Demand**—filterable by category and urgency.
3. **Demand & Stock:** Rising vs. slowing product demand cards, current shelf stock vs. expected 7-day sales chart, interactive product-level 7-day forecast cone (`P10–P90`), and expandable model evaluation metrics.
4. **Prevent Food Waste:** Batch-level expiry tracker with plain-language shelf actions, category/urgency filters, and expandable Monte Carlo risk tier breakdowns.
5. **AI Recommendations:** Actionable recommendation cards separated into **Projected Benefit (Pending)** vs. **Projected Benefit (Approved)**, human-authorization notice, `Approve` / `Reject` review controls strictly on `PENDING` items, `Decision Recorded` reviewer audit badges on reviewed items, and expandable Gemini rationale + audit table.
6. **Performance:** Projected waste reduction and projected INR benefit separated by `Approved` vs. `Pending` status, side-by-side 7-day *Without Regular Restocking* vs. *With Smart Regular Restocking* simulation comparison, and store-wise or category-wise projected impact breakdowns.
7. **User Management *(Admin Only)*:** Pending Store Manager registration review queue (`Approve` / `Reject`) with sidebar badge count and full user directory audit table.

---

## Authentication, User Roles & Security

- **Administrator (`admin`):** Network-wide visibility across all 6 Mysuru stores, store-scope selector on `Overview` and the sidebar, access to `User Management` to approve/reject Store Manager registrations, and pipeline refresh controls.
- **Store Manager (`store_user`):** Strictly locked to a single `assigned_store_id`. Store switchers and `User Management` are hidden, and every SQLite read query and recommendation approval enforces `WHERE store_id = ?` isolation.
- **Public Store User Registration:** New applicants register via the **Create Account** tab (`Full Name`, `Email`, `Username`, `Store Selection`, `Password`). Accounts are created with `role='store_user'` and `account_status='PENDING'` (`is_active=0`) and cannot sign in until approved by an Administrator.
- **Security Controls:**
  - Passwords hashed with **PBKDF2-HMAC-SHA256** (`260,000` iterations, random 16-byte salt) and verified via `hmac.compare_digest`.
  - Sessions signed with **HMAC-SHA256** over `(username, role, assigned_store_id, issued_at)` enforcing an **8-hour (`28,800`s) session TTL**.
  - Sliding-window failed-login rate limiting (`5` failed attempts within `300` seconds), safe application-state cleanup on logout, and `PRAGMA query_only = ON` read-only database connections for read queries.
  - **Production Mode (`APP_ENV=production`):** Automatically disables demo quick-login accounts and default passwords, requiring an explicit strong `ZW_ADMIN_PASSWORD` (`>= 12` characters) when bootstrapping an uninitialized database.

---

## Verified Benchmark & Simulation Metrics

> **Important Note:** All dataset, forecasting, Monte Carlo, and agent benefit figures below come from the reproducible 24-month synthetic Mysuru grocery benchmark (`seed=42`) and represent **simulated model projections**, not realized physical store revenue or recovered cash.

| Pipeline Stage | Metric | Result |
| :--- | :--- | :--- |
| **Synthetic Benchmark Scope** | Stores / Products / Horizon | `6` Mysuru stores, `14` SKUs (`Dairy`, `Bakery`, `Produce`), `24` months (`61,320` sales rows, `41,848` lots) |
| **LightGBM Quantile Forecast** *(n = 8,531 eligible test rows)* | Point Forecast Error (`MAE` / `RMSE` / `WMAPE`) | **`7.65` MAE** (vs. `8.94` baseline, `-14.4%`), **`10.41` RMSE** (vs. `12.18` baseline, `-14.5%`), **`25.17%` WMAPE** (vs. `29.41%` baseline) |
| **LightGBM Quantile Forecast** | Calibration (`Mean Pinball Loss` / `P10–P90 Coverage`) | **`2.39`** mean pinball loss, **`78.40%`** empirical coverage on nominal `80%` interval |
| **Monte Carlo 7-Day Simulation** *(`84` pairs × `1,000` paths)* | Mean Stockout Probability (Simulated) | **`98.3%`** (*Without Restocking*) → **`23.0%`** (*With Smart Restocking*, **`-75.3 pp`**) |
| **Monte Carlo 7-Day Simulation** | Projected 7-Day Risk Exposure (Simulated) | **`₹6,76,642`** (*Without Restocking*) → **`₹15,975`** (*With Smart Restocking*, **`₹6,60,666` / `97.6%`** projected exposure reduction) |
| **5-Agent Advisory Pipeline** | Latest Network Advisory Cycle | **`59`** validated `PENDING` advisories across all 5 roles (`12` Demand, `15` Freshness, `12` Transfer, `2` Markdown, `18` Replenishment) |

---

## Project Architecture

```text
zero-waste-grocery/
├── app.py                        # Streamlit application entrypoint
├── path_setup.py                 # Registers frontend/, backend/, and tools/ on sys.path
├── pytest.ini                    # Pytest pythonpath & tools/tests/ discovery config
├── Dockerfile                    # Non-root production container specification (Cloud Run ready)
├── .dockerignore                 # Excludes secrets, .venv, .git, local DBs, and caches from images
├── .env.example                  # Placeholder environment variable template
├── requirements.txt              # Pinned runtime and test dependencies
├── zero-waste-grocery-cover.png  # Project cover banner (560x280)
├── .streamlit/
│   └── config.toml               # Light SaaS theme palette and local dev server settings
├── frontend/
│   └── dashboard/
│       ├── assets/logo.svg       # Custom emerald leaf & forecast spark brand logo
│       ├── auth.py               # RBAC login, 8h HMAC session tokens, rate limiting & registration UI
│       ├── alerts.py             # 4-category deduplicated observed-only alert engine
│       ├── styles.py             # Light & Dark SaaS CSS design system, animations & card components
│       ├── charts.py             # Theme-adaptive Plotly chart builders
│       ├── layout.py             # Role-aware sidebar navigation & store scope controls
│       └── views.py              # Renderers for all 7 dashboard pages
├── backend/
│   ├── config/
│   │   ├── logging_config.py     # Structured logging setup
│   │   └── settings.py           # Typed environment settings & production auth guards
│   ├── data/
│   │   ├── products.py           # 6 Mysuru stores & 14 perishable SKU catalog definitions
│   │   ├── schemas.py            # Canonical domain schemas
│   │   ├── simulator.py          # 24-month retail & FEFO simulator (observed vs. ground-truth split)
│   │   ├── loader.py             # CSV/SQLite ingestion interfaces
│   │   ├── preprocessor.py       # Telemetry cleaning routines
│   │   └── features.py           # Domain feature helpers
│   ├── forecasting/
│   │   ├── preprocessing.py      # Chronological train/val/test split & censoring flags
│   │   ├── features.py           # Lag, rolling, calendar, weather & promo feature engineering
│   │   ├── model.py              # LightGBM quantile booster wrapper (P10 / P50 / P90)
│   │   ├── train.py              # CLI & programmatic model training + evaluation persistence
│   │   ├── predict.py            # CLI & programmatic 7-day recursive quantile inference
│   │   ├── evaluation.py         # MAE, RMSE, WMAPE, Pinball Loss & interval coverage metrics
│   │   └── pipeline.py           # End-to-end ForecastPipeline wrapper
│   ├── risk_engine/
│   │   ├── distributions.py      # Calibrated P10/P50/P90 stochastic demand sampler
│   │   ├── inventory_simulator.py # Daily FEFO lot consumption & spoilage simulator
│   │   ├── replenishment_policy.py # Cycle- and shelf-life-aware replenishment schedule builder
│   │   ├── monte_carlo.py        # Vectorized/paired Monte Carlo simulation runner
│   │   ├── risk_classifier.py    # GREEN / YELLOW / ORANGE / RED risk tier classification
│   │   └── pipeline.py           # CLI & programmatic paired scenario comparison pipeline
│   ├── agents/
│   │   ├── gemini_client.py      # Resilient google-genai wrapper with key redaction & retries
│   │   ├── prompts.py            # System instructions for the 5 specialized agents
│   │   ├── schemas.py            # Pydantic structured-output schemas
│   │   ├── validators.py         # Deterministic calculators & cross-agent batch conservation
│   │   ├── context_builder.py    # Observed-only SQLite context builder
│   │   ├── demand_agent.py       # DemandAgent implementation
│   │   ├── freshness_agent.py    # FreshnessAgent implementation
│   │   ├── transfer_agent.py     # TransferAgent implementation
│   │   ├── markdown_agent.py     # MarkdownAgent implementation
│   │   └── replenishment_agent.py # ReplenishmentAgent implementation
│   ├── orchestrator/
│   │   ├── state.py              # Workflow state & run summary dataclasses
│   │   └── workflow.py           # CLI & programmatic 5-agent ZeroWasteOrchestrator
│   └── database/
│       ├── connection.py         # SQLite connection manager (read-only query_only & FUSE fallback)
│       ├── schema.py             # Idempotent DDL, migrations, PBKDF2 hashing & user bootstrap
│       ├── db.py                 # Store-scoped SQLite queries, registration & approval persistence
│       └── repository.py         # Agent recommendation repository
└── tools/
    ├── evaluation/               # Offline forecast & business metric evaluators
    └── tests/                    # 62 automated unit, integration, RBAC, security & AppTest UI tests
```

---

## Fresh-Clone Installation & Pipeline Initialization

Because runtime SQLite databases (`storage/`) and generated datasets (`backend/data/generated/`) are excluded from Git, follow these steps on a fresh clone to initialize the full pipeline locally:

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/GV-Puneeth/zero-waste-grocery.git
cd zero-waste-grocery

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set your `GEMINI_API_KEY` if you want live Gemini reasoning during agent orchestration (if omitted, the orchestrator automatically uses its deterministic safety fallback):

- `APP_ENV`: `development` (enables local demo quick-login preview) or `production` (disables demo accounts/default passwords and requires `ZW_ADMIN_PASSWORD`).
- `GEMINI_API_KEY`: Google Gemini API key (never commit `.env`).
- `GEMINI_MODEL`: Gemini model identifier (default `gemini-2.5-flash`).
- `AUTH_SESSION_SECRET`: Random secret string used to sign 8-hour HMAC session tokens.
- `ZW_ADMIN_PASSWORD`: Required when `APP_ENV=production` (must be at least 12 characters and non-default).
- `SQLITE_DB_PATH`: Path to SQLite database file (default `./storage/zero_waste.db`).
- `SQLITE_JOURNAL_MODE`: `WAL` for local disks; set to `DELETE` when mounting over Google Cloud Storage FUSE.

### 3. Initialize Data, Forecasts, Risk Simulations & Agent Recommendations

Run the 5 pipeline modules in sequence from the repository root:

```bash
# 1. Generate 24 months of Mysuru retail telemetry (6 stores, 14 SKUs) into SQLite & CSV
python -m backend.data.simulator

# 2. Train LightGBM quantile forecaster (P10 / P50 / P90) and persist evaluation metrics
python -m backend.forecasting.train

# 3. Generate 7-day probabilistic demand forecasts across all 84 store-SKU pairs
python -m backend.forecasting.predict

# 4. Run 1,000-simulation FEFO Monte Carlo scenario comparison (Without vs. Policy Restocking)
python -m backend.risk_engine.pipeline

# 5. Execute the 5-Agent Gemini advisory & deterministic batch-conservation workflow
python -m backend.orchestrator.workflow
```

### 4. Launch the Application Locally

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser:
- In `APP_ENV=development`, you can use **⚡ Admin Login** (all 6 Mysuru stores + User Management), **🏪 Try Demo User** (scoped to *Mysuru Central*), **Sign In**, or **Create Account** to test the pending-registration → Admin-approval workflow.
- In `APP_ENV=production`, demo quick-login buttons are hidden and only explicitly provisioned or Admin-approved accounts can sign in.

---

## Running the Automated Test Suite

Run all 62 unit, forecasting, Monte Carlo, agent validation, RBAC store-isolation, session-security, and Streamlit `AppTest` UI tests:

```bash
pytest -v
```

---

## Docker & Google Cloud Run Deployment

### Local Container Build & Run

```bash
docker build -t zero-waste-grocery .
docker run --rm -p 8501:8501 \
  -e APP_ENV=production \
  -e ZW_ADMIN_PASSWORD="<your-strong-12plus-char-admin-password>" \
  -e AUTH_SESSION_SECRET="<your-random-32-byte-hex-secret>" \
  -e GEMINI_API_KEY="<your-gemini-api-key>" \
  zero-waste-grocery
```

### Google Cloud Run Notes

- The container runs as non-root `appuser`, disables Streamlit file watching in production, and binds automatically to Cloud Run's injected `${PORT}` environment variable (defaulting to `8501` locally) with Cloud Run reverse-proxy WebSocket compatibility flags (`--server.enableCORS=false --server.enableXsrfProtection=false`).
- To persist SQLite records across Cloud Run scale-to-zero events, mount a Google Cloud Storage bucket onto `/mnt/storage` (Cloud Run Gen2 execution environment with `--max-instances=1`), pre-upload your initialized `zero_waste.db` and `models/` directory, and set:
  - `SQLITE_DB_PATH=/mnt/storage/zero_waste.db`
  - `MODEL_DIR=/mnt/storage/models`
  - `SQLITE_JOURNAL_MODE=DELETE`
  - Inject `GEMINI_API_KEY`, `AUTH_SESSION_SECRET`, and `ZW_ADMIN_PASSWORD` from **Google Secret Manager**.
