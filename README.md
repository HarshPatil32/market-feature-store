# market-feature-store

A backend service that ingests daily and intraday OHLCV bars from a market data provider into a canonical PostgreSQL schema, records every fetch as a raw payload, runs data quality checks on each batch, and computes versioned technical features (moving averages, returns, volatility, RSI, volume ratios) from the stored bars. Ingestion is tracked as runs with their own status and counters, so a failed backfill can be resumed and stored data can be rebuilt from raw payloads without calling the provider again.

## Why I Built This

Market data from a vendor isn't clean or complete. Requests time out or get rate limited, a range comes back short, a bar has a high below its low, a symbol quietly stops updating. If features are computed straight from whatever came back, those problems end up baked into every downstream number with no way to trace them.

This project puts a storage and audit layer between the provider and the features: raw responses are kept, bars are validated and stored under one schema regardless of source, every ingestion is a run with a recorded outcome, and features are computed from stored bars under an explicit name and version. It currently has one real provider (Alpaca) behind a provider interface, plus a deterministic fake provider used by the tests.

## Architecture

```mermaid
flowchart TD
    API["FastAPI HTTP API<br/>/symbols /features /ingestion"]
    SCHED["APScheduler cron job<br/>optional, INCREMENTAL_SCHEDULE"]
    ORCH["Ingestion orchestrators<br/>backfill / incremental / reprocess"]
    PROV["MarketDataProvider<br/>AlpacaProvider (retries, pagination)"]
    RAW["raw_market_data<br/>JSONB payload, or S3/MinIO above threshold"]
    VAL["Validation<br/>per-bar quality checks"]
    DQ["data_quality_checks<br/>write-once audit rows"]
    BARS["market_bars<br/>unique (symbol, timeframe, timestamp)"]
    RUNS["ingestion_runs<br/>status + fetched/inserted/failed"]
    SYM["symbols<br/>coverage_start / coverage_end"]
    FEAT["Feature engine<br/>registry of versioned Feature classes"]
    FV["feature_values<br/>upsert per (symbol, timestamp, definition)"]

    API -->|POST /ingestion/incremental| ORCH
    SCHED --> ORCH
    ORCH -->|fetch in chunks| PROV
    ORCH --> RAW
    RAW --> VAL
    VAL --> DQ
    ORCH -->|insert, skip existing| BARS
    ORCH --> RUNS
    ORCH -->|recompute bounds| SYM
    RAW -->|reprocess without refetching| ORCH
    API -->|POST /features/compute| FEAT
    BARS --> FEAT
    FEAT --> FV
```

| Component | Responsibility |
|---|---|
| **Provider layer** | `MarketDataProvider` ABC with `fetch_historical_bars` / `fetch_latest_bars`. `AlpacaProvider` calls Alpaca's `/v2/stocks/bars`, follows `next_page_token`, and retries timeouts, 429s, and 5xx with exponential backoff (honoring `Retry-After`). A factory picks the provider from `PROVIDER_NAME`. |
| **Canonical `Bar`** | Frozen Pydantic model shared by every layer: ticker, UTC timestamp, timeframe, `Decimal` OHLCV, source. Rejects non-positive prices and negative volume at construction. |
| **Raw storage** | Every fetched batch is written to `raw_market_data` with its request params before anything else happens. Payloads over `RAW_PAYLOAD_S3_THRESHOLD_BYTES` go to S3-compatible storage (MinIO in Compose) when it's configured, with only the object key kept in Postgres. |
| **Validation** | Per-bar checks run on every batch; results are persisted to `data_quality_checks` tagged with the run and symbol. |
| **Backfill orchestrator** | Splits a date range into timeframe-sized chunks, fetches each, stores raw, validates, inserts bars, and commits progress after every chunk. Resumable from a failed run. |
| **Incremental orchestrator** | Fetches from a symbol's `coverage_end` (or a lookback window if it has none) up to now. Runs on demand via the API or on a cron schedule for stale symbols. |
| **Reprocess** | Rebuilds `market_bars` from stored raw rows, optionally filtered by run or time range, without any provider calls. |
| **Feature engine** | In-process registry of `Feature` subclasses keyed by `(name, version)`. Computes from stored bars with pandas and upserts finite values into `feature_values`. |
| **FastAPI API** | Symbol registry, feature definitions, incremental trigger, feature computation, health checks. |

## Data Model

Managed by Alembic (`alembic/versions/`).

| Table | Purpose | Key constraints |
|---|---|---|
| `symbols` | Tracked tickers, asset type, active flag, and coverage bounds (`coverage_start`, `coverage_end`, `last_ingested_at`) | `symbol` unique |
| `ingestion_runs` | One row per backfill / incremental / reprocess run: `status` (`pending`, `running`, `succeeded`, `failed`), `fetched`, `inserted`, `failed`, `error_message`, start/finish times | FK to `symbols` |
| `raw_market_data` | Request params and response payload (JSONB inline, or `payload_object_key` in object storage) plus payload size, per fetch | FKs to `ingestion_runs`, `symbols` |
| `market_bars` | Canonical OHLCV bars, `Numeric(18,8)` prices, `Numeric(20,8)` volume | unique `(symbol_id, timeframe, timestamp)` |
| `data_quality_checks` | Write-once check results: `check_name`, `severity` (`info`/`warning`/`error`), message, `affected_timestamp` | FKs to `ingestion_runs`, `symbols` |
| `feature_definitions` | Feature name, version, lookback window, description, active flag | unique `(name, version)` |
| `feature_values` | Computed values with `computed_at` | unique `(symbol_id, timestamp, feature_definition_id)` |

## Data Quality Checks

Checks live in `backend/validation/validator.py`. The per-bar set (`DEFAULT_CHECKS`) runs automatically on every batch during backfill and incremental ingestion, and optionally during reprocess.

| Check | Severity | Runs in the pipeline |
|---|---|---|
| `high_lt_low` | error | Yes |
| `open_close_outside_range` (open or close outside `[low, high]`) | error | Yes |
| `zero_volume` / `negative_volume` (per symbol+timeframe severity overrides) | warning / error | Yes |
| `negative_prices` | error | Yes |
| `missing_trading_days` (daily) / `missing_timestamps` (intraday) | warning | No, implemented and tested as standalone functions |
| `price_jump` (close-to-close move above a threshold, default 20%) | warning | No, standalone |
| `stale_symbol` (no ingestion within a per-timeframe max age) | warning / error | No, standalone |
| `duplicate_bar` (bar already stored, checked against the DB) | warning | No, standalone |
| `empty_provider_response`, `incomplete_backfill_range` | error / warning | No, standalone |

Separately from those checks, staleness drives scheduling: `detect_stale_symbols` returns active symbols whose `coverage_end` is missing or older than a threshold, and that's what the incremental endpoint and cron job ingest. Duplicate bars can't be stored twice because of the `market_bars` unique constraint.

## Key Engineering Decisions

### Raw first, then normalize
Each fetched batch is written to `raw_market_data`, with the request params that produced it, in the same transaction as its bars and before normalization and validation run (validation runs inside a savepoint). Because every committed chunk has its raw payload stored, `reprocess_from_raw` can rebuild bars from what was fetched with corrected logic, and fixing a parsing bug doesn't cost another round of API calls against a rate-limited provider. The raw rows also double as the backfill's progress record: resume uses their `request_params` to know which chunks are done.

### Insert-if-not-exists for ingestion, upsert for reprocess
Backfill and incremental use `INSERT ... ON CONFLICT DO NOTHING` on `(symbol_id, timeframe, timestamp)`. Rerunning an overlapping range is safe and reports `inserted = 0` for bars already present instead of silently overwriting them. Reprocess uses `ON CONFLICT DO UPDATE`, because the point of reprocessing is to replace stored bars with a corrected interpretation of the raw data.

### Chunked, resumable backfills
`chunk_date_range` splits a backfill into windows sized per timeframe (7 days for `1m`, 365 for `1d`, and so on) so a single request stays within what the provider will return. The run's counters are committed after each chunk. If a chunk fails, the run is marked `failed` with the chunk range in `error_message`, and coverage is synced for whatever was inserted. Passing `resume_run_id` reloads that run, skips any chunk that already has a raw row under it, and continues adding to the same counters. Chunks that fall entirely inside the symbol's existing bar coverage are skipped without a provider call.

### Runs as first-class records
Every backfill, incremental, and reprocess creates an `ingestion_runs` row and moves it `pending -> running -> succeeded/failed`. Raw rows and quality checks reference the run, and the run ID is bound into structured logs (structlog contextvars). "What happened to AAPL last night" is answered by querying a table rather than grepping logs.

### Coverage derived from bars
`coverage_start` / `coverage_end` on `symbols` are recomputed from `MIN`/`MAX(timestamp)` in `market_bars` after any run that inserted bars, rather than incremented by hand. Incremental ingestion starts from `coverage_end`, so coverage always reflects what's actually stored.

### Versioned features with a DB check
Each feature is a class with a frozen `FeatureSpec` (name, version, inputs, lookback window) registered by decorator. Before computing, the engine loads the matching `feature_definitions` row and fails if it's missing or its `lookback_window` disagrees with the code, so code and stored definitions can't drift silently. The first `lookback_window - 1` values are forced to NaN and non-finite values are never written, so warm-up periods don't produce misleading numbers. Values are upserted, so recomputing a range is idempotent.

### Per-symbol failure isolation
Bulk incremental ingestion and feature computation run each symbol separately (feature computation inside its own savepoint) and return `succeeded`/`computed` and `failed` maps. One bad symbol doesn't roll back or block the rest.

## Features

18 features are registered (`backend/features/`). Windows are bar rows, not calendar days.

| Group | Features |
|---|---|
| Moving averages | `sma_5`, `sma_20`, `sma_50`, `sma_200`, `price_vs_sma_20` |
| Returns / momentum | `daily_return`, `log_return`, `return_5d`, `return_20d`, `momentum_20d`, `momentum_60d`, `cumulative_return` |
| Volatility | `volatility_5d`, `volatility_20d`, `volatility_60d` (sample std of daily returns, not annualized) |
| Oscillator | `rsi_14` (Wilder smoothing; a non-finite price change resets state) |
| Volume | `volume_sma_20`, `volume_spike_ratio_20` |

Definitions are seeded from `config/feature_definitions.json` at startup when `FEATURE_DEFINITIONS_PATH` is set; existing `(name, version)` rows are left alone. That file also contains an `ema_50` definition that has no implementation yet, so it's listed by `/features` but never computed.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness |
| `GET` | `/health/db` | Runs `SELECT 1` against Postgres |
| `POST` | `/symbols` | Register a symbol (`{"symbol": "aapl", "asset_type": "equity"}`); ticker is normalized to upper case; `409` if it exists |
| `GET` | `/symbols` | List symbols (`active`, `limit` ≤ 200, `offset`) |
| `GET` | `/symbols/{symbol}` | One symbol with its coverage; `404` if unknown |
| `POST` | `/symbols/{symbol}/backfill` | Creates a `pending` backfill run record for the symbol (does not execute it) |
| `POST` | `/symbols/{symbol}/incremental` | Creates a `pending` incremental run record (does not execute it) |
| `POST` | `/ingestion/incremental` | Runs incremental ingestion now for every active symbol stale beyond `stale_threshold_hours` (default 24) at `timeframe` (default `1d`) |
| `GET` | `/features` | List feature definitions (`active`, `limit`, `offset`) |
| `GET` | `/features/{name}` | All versions of a feature; `404` if unknown |
| `GET` | `/features/{name}/active` | Highest active version of a feature |
| `POST` | `/features/compute` | Compute and store features for up to 20 symbols |

The backfill and reprocess orchestrators themselves (`backend/ingestion/backfill.py`, `backend/ingestion/reprocess.py`) are called from Python; there's no endpoint or CLI that executes them yet.

Example `POST /features/compute`:

```json
{
  "symbols": ["AAPL", "MSFT"],
  "features": ["sma_20", "rsi_14"],
  "timeframe": "1d",
  "start": "2025-01-01T00:00:00Z",
  "end": "2025-06-30T00:00:00Z"
}
```

`features` is optional (omit it to compute everything registered). The response maps each symbol to the number of values written, or to an error message:

```json
{
  "computed": {"AAPL": 252, "MSFT": 252},
  "failed": {}
}
```

## Testing

806 tests currently pass (`pytest`). Tests that touch the database run against a real Postgres 16 started by testcontainers, migrated with Alembic once per session, with each test wrapped in a rolled-back transaction.

| Category | Files | Covers |
|---|---|---|
| Domain / unit | `test_bar.py`, `test_config.py`, `test_chunking.py`, `test_symbol_schemas.py`, `test_logging.py` | Bar invariants, settings validation, chunk boundaries, ticker rules |
| Providers | `test_provider_adapter.py`, `test_provider_base.py`, `test_provider_factory.py`, `test_provider_fake.py` | Alpaca pagination, retries, `Retry-After`, malformed payloads (mocked HTTP); factory selection; fake provider determinism |
| Normalization / validation | `test_normalizer.py`, `test_validator.py` | Field mapping, duplicate timestamps, every quality check and its thresholds |
| Repositories / services | `test_*_repository.py`, `test_symbol_service.py`, `test_raw_market_data_service.py`, `test_data_quality_service.py`, `test_ingestion_run_trigger_service.py` | Constraints, upsert vs insert-if-not-exists, coverage sync, object-store offload |
| Ingestion | `test_ingestion_pipeline.py`, `test_backfill.py`, `test_incremental_orchestrator.py`, `test_reprocess.py` | Raw-then-validate flow, chunked backfill, resume after failure, rebuild from raw |
| Features | `test_feature_*.py` | Each feature's math and warm-up behavior, registry, seeding, calculator, idempotent recompute |
| API | `test_symbols_endpoint.py`, `test_features_endpoint.py`, `test_health.py` | Endpoint responses and error codes |
| Migrations | `test_migrations.py` | Alembic upgrade applies cleanly |

CI (`.github/workflows/ci.yml`) runs `ruff check`, `black --check`, `mypy backend` (strict), and `pytest` on Python 3.11 for every pull request and push to `main`. The same three linters run as pre-commit hooks.

## Running the Project

Requires Python 3.11+ and Docker (for Postgres, and for the test suite's testcontainers).

```bash
git clone https://github.com/HarshPatil32/market-feature-store.git
cd market-feature-store

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps

cp .env.example .env          # add your Alpaca key ID and secret
```

Start Postgres (exposed on `localhost:5433`), apply migrations, and run the API:

```bash
docker compose up -d postgres
alembic upgrade head
FEATURE_DEFINITIONS_PATH=config/feature_definitions.json uvicorn backend.main:app --reload
```

Try it:

```bash
curl http://localhost:8000/health/db
curl -X POST http://localhost:8000/symbols -H 'Content-Type: application/json' -d '{"symbol": "AAPL"}'
curl -X POST 'http://localhost:8000/ingestion/incremental?timeframe=1d'
curl -X POST http://localhost:8000/features/compute -H 'Content-Type: application/json' -d '{"symbols": ["AAPL"]}'
```

`docker compose up` also builds and runs the API as the `backend` service on port 8000. The image doesn't run migrations or include `config/`, so run `alembic upgrade head` from the host first. For object storage, `docker compose --profile minio up` adds MinIO and creates the bucket; set `S3_BUCKET`, `S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY` to turn offloading on.

Run the checks:

```bash
pytest                 # starts its own Postgres container; doesn't use .env's database
ruff check .
black --check .
mypy backend
```

### Configuration

Read from environment variables or `.env` (`backend/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | required | `postgresql+asyncpg://...` |
| `PROVIDER_API_KEY` / `PROVIDER_API_SECRET` | required | Alpaca key ID and secret |
| `PROVIDER_NAME` | `alpaca` | Provider used by the factory (`alpaca` is the only one registered) |
| `ENVIRONMENT` | `development` | `development` logs to console; `staging`/`production` log JSON |
| `LOG_LEVEL` | `INFO` | Root log level |
| `INCREMENTAL_SCHEDULE` | unset | Crontab string; when set, a scheduler runs `1d` incremental ingestion for stale symbols |
| `INCREMENTAL_LOOKBACK_DAYS` | `7` | Start window for symbols with no coverage yet |
| `INCREMENTAL_STALE_THRESHOLD_HOURS` | `24` | Staleness threshold for the scheduled job |
| `FEATURE_DEFINITIONS_PATH` | unset | JSON file of feature definitions to seed at startup |
| `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_REGION` | unset / `us-east-1` | Object storage for large raw payloads; off unless bucket and both keys are set |
| `RAW_PAYLOAD_S3_THRESHOLD_BYTES` | `262144` | Payloads larger than this go to object storage |

## Project Structure

```
market-feature-store/
├── backend/
│   ├── main.py                 # FastAPI app + lifespan: seeds feature definitions, starts scheduler
│   ├── api/router.py           # HTTP routes
│   ├── config.py               # Settings from env / .env
│   ├── db.py                   # Async engine and session dependency
│   ├── logging.py              # structlog setup, ingestion run ID binding
│   ├── bar.py                  # Canonical Bar model
│   ├── providers/              # MarketDataProvider ABC, AlpacaProvider, FakeProvider, factory
│   ├── normalization/          # Provider payload -> Bar mapping
│   ├── validation/validator.py # Data quality checks
│   ├── ingestion/              # backfill, incremental, reprocess, chunking, raw->validate pipeline
│   ├── jobs/scheduler.py       # APScheduler cron job for incremental ingestion
│   ├── features/               # Feature base, registry, implementations, calculator, seeding
│   ├── services/               # Business logic between API/orchestrators and repositories
│   └── storage/                # ORM models, repositories, Pydantic schemas, S3 object store
├── alembic/versions/           # Schema migrations
├── config/feature_definitions.json
├── tests/                      # 806 tests: unit, provider, repository, ingestion, feature, API, migration
├── docker-compose.yml          # postgres, backend, optional minio profile
├── Dockerfile
├── pyproject.toml
├── requirements.txt / requirements-dev.txt   # pip-compile lockfiles
└── .github/workflows/ci.yml
```

## Tech Stack

Python 3.11, FastAPI, Pydantic v2 / pydantic-settings, SQLAlchemy 2.0 (async) with asyncpg, Alembic, PostgreSQL 16, pandas / NumPy (features), httpx (provider client), APScheduler, boto3 (S3 / MinIO), structlog, pytest / pytest-asyncio, testcontainers, ruff, black, mypy (strict), pip-tools, Docker Compose, GitHub Actions.

## Design Scope / Tradeoffs

Ingestion runs inside the API process (on request or from the in-process scheduler), one symbol at a time, rather than on a separate worker queue. That keeps the run lifecycle and failure handling easy to follow and test, at the cost of throughput and of long backfills tying up a request. The bars, runs, and raw payloads are all in Postgres, so moving execution onto workers later wouldn't change the data model. Alpaca is the only live provider so far; the provider interface, the `source` field on `Bar`, and the per-source normalizer map are where another one would plug in.

---

Harsh Patil, 2027
