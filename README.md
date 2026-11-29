# Rayn Strategy Research

[![CI](https://github.com/Leonard-Don/rayn-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/Leonard-Don/rayn-strategy/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB)
![License](https://img.shields.io/badge/license-MIT-blue)

Rayn Strategy Research is a Python scaffold for crypto-market strategy research,
offline backtesting, stress testing, and simulated monitoring.

This repository is intentionally account-disconnected:

- no exchange-account integration
- no signed exchange requests
- no automated trade placement
- no generated runtime evidence committed as source

It is research software only, not investment advice.

## What Is Included

- bounded grid and momentum research engines
- risk checks, market filters, and indicator helpers
- offline backtest runners
- public market-data fetcher for klines
- TOML strategy profiles
- unit and behavior tests

## Layout

- `src/rayn_strategy/` - core engines, indicators, risk logic, and config loading.
- `configs/active/` - current comparison profiles.
- `configs/research/` - research and stress-test profiles.
- `configs/baselines/` - examples and baseline profiles.
- `tools/` - data fetchers, analysis tools, and report helpers.
- `data/README.md` - expected market-data CSV format.
- `reports/README.md` - artifact policy for generated reports.
- `tests/` - regression tests.

## Quick Start

Install the package in editable mode (Python 3.12+), then run lint and tests:

```bash
python3 -m pip install -e '.[dev]'   # use '.[dev,plot]' to generate charts
ruff check . && ruff format --check .
python3 -m pytest -q
```

### Try the offline sample

The 12 synthetic hourly bars in `examples/offline/` yield eight completed
trades and a final equity of 10,039.82 USDT in the baseline backtest.

```bash
python3 run_backtest.py --data examples/offline \
  --config examples/offline/fixture.toml --symbols BTCUSDT \
  --trades-out reports/evidence/offline-trades.csv
```

The paper demo uses the same bars and the fixture's momentum profile. It writes
eight marked-equity snapshots and seven local order intents (four opens and three
closes). Re-running the demo replaces both CSVs.

```bash
python3 tools/momentum_paper.py --data examples/offline \
  --config examples/offline/fixture.toml --symbols BTCUSDT --demo 8 \
  --equity-out reports/runtime/offline-paper-equity.csv \
  --ledger reports/runtime/offline-paper-ledger.csv
python3 tools/sim_review_report.py --initial-equity 10000 \
  --equity reports/runtime/offline-paper-equity.csv \
  --ledger reports/runtime/offline-paper-ledger.csv
```

The review requires both CSVs. Equity rows require `timestamp` and `marked_equity`.
The ledger requires `timestamp`, `action` and `symbol`. A header-only ledger is
valid when the run generated zero intents.

### Run with your own data

Put CSV files in `data/`, one file per symbol:

```text
BTCUSDT.csv
ETHUSDT.csv
SOLUSDT.csv
```

Each CSV should contain:

```text
timestamp,open,high,low,close,volume
```

Run a baseline backtest:

```bash
python3 run_backtest.py \
  --data data \
  --config configs/baselines/config.optimized.toml \
  --symbols BTCUSDT,ETHUSDT,ZECUSDT \
  --trades-out reports/evidence/example-trades.csv
```

Fetch public Binance USD-M kline data:

```bash
python3 tools/fetch_binance_klines.py \
  --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT \
  --interval 1h \
  --start 2026-02-01 \
  --end 2026-05-31 \
  --out data \
  --skip-errors
```

Run a bounded-grid research backtest:

```bash
python3 run_grid_backtest.py \
  --data data \
  --config configs/research/config.bounded-grid-research.toml \
  --symbols BTCUSDT,ETHUSDT,ZECUSDT \
  --trades-out reports/evidence/grid-example-trades.csv
```

Run monthly forward-window validation:

```bash
python3 tools/walk_forward.py \
  --data data \
  --config configs/baselines/config.optimized.toml \
  --symbols BTCUSDT,ETHUSDT,ZECUSDT \
  --start 2026-02-01 \
  --first-test 2026-03-01 \
  --end 2026-05-31 \
  --out reports/evidence/walk-forward-example.csv
```

Run momentum validation with a chosen profile. Each symbol must cover every
bar in the requested UTC range. Set `--interval-minutes` for non-hourly bars.
Omit the dates to use the default 2021–2025 windows.

```bash
python3 tools/validate_multicycle.py --data data_multicycle \
  --config config.rayn-momentum-paper.toml --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT \
  --start 2022-01-01 --end 2023-01-01 --chart reports/evidence/momentum-2022.png
```

## Research Notes

Generated CSV, PNG, JSON, and Markdown outputs belong under `reports/evidence/`
or `reports/runtime/` and are ignored by default. Keep durable methodology in
source-controlled docs only after removing local account state and generated
cache data.

## Safety Boundary

The project should remain an offline research repository. Any future account
connector, signing client, or automated trading path should stay outside this
public codebase unless it is reviewed and intentionally re-scoped.

## License

MIT License. See [LICENSE](LICENSE).
