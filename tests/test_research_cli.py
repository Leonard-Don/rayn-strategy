from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

import run_backtest
import run_grid_backtest
from rayn_strategy.backtest import load_candles
from tools import fetch_binance_klines, momentum_paper, multicycle, sim_review_report

FIXTURE = Path(__file__).resolve().parents[1] / "examples/offline"


@pytest.mark.parametrize("runner", [run_backtest, run_grid_backtest])
def test_cli_rejects_duplicate_symbols_before_reading_market_files(monkeypatch, capsys, runner):
    monkeypatch.setattr(
        sys, "argv", ["run", "--data", "missing", "--config", "missing", "--symbols", "BTCUSDT, btcusdt"]
    )
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert "duplicate symbol: BTCUSDT" in capsys.readouterr().err


def test_market_coverage_reports_gaps_per_symbol_and_respects_exclusive_end():
    candles = load_candles(FIXTURE / "BTCUSDT.csv")
    start, end = candles[0].timestamp, replace(candles[-1], timestamp="2026-02-01T12:00:00+00:00").timestamp
    interval = timedelta(hours=1)
    multicycle.check_coverage({"BTCUSDT": candles}, start, end, interval)
    with pytest.raises(ValueError) as exc:
        multicycle.check_coverage({"BTCUSDT": candles[:4] + candles[5:], "ETHUSDT": candles[:-1]}, start, end, interval)
    assert "BTCUSDT: expected 2026-02-01T04:00:00+00:00" in str(exc.value)
    assert "ETHUSDT: missing bar at 2026-02-01T11:00:00+00:00" in str(exc.value)


@pytest.mark.parametrize(("successes", "status"), [(set(), 1), ({"ETHUSDT"}, 0)])
def test_fetch_skip_errors_requires_some_data(monkeypatch, tmp_path, capsys, successes, status):
    monkeypatch.setattr(
        fetch_binance_klines,
        "parse_args",
        lambda: argparse.Namespace(
            out=tmp_path,
            start="2026-02-01",
            end="2026-02-02",
            symbols=["BTCUSDT", "ETHUSDT"],
            interval="1h",
            request_limit=20,
            skip_errors=True,
        ),
    )
    monkeypatch.setattr(fetch_binance_klines.time, "sleep", lambda _: None)

    def sample(symbol, *_args):
        if symbol == "BTCUSDT":
            raise RuntimeError("blocked")
        return [[0, 1, 1, 1, 1, 1]] if symbol in successes else []

    monkeypatch.setattr(fetch_binance_klines, "fetch_symbol", sample)
    assert fetch_binance_klines.main() == status
    assert {file.stem for file in tmp_path.glob("*.csv")} == successes
    assert f"Downloaded {len(successes)}/2 symbols" in capsys.readouterr().err


def test_demo_equity_and_ledger_can_be_reviewed_twice_without_duplicate_rows(monkeypatch, tmp_path, capsys):
    equity, ledger = tmp_path / "equity.csv", tmp_path / "ledger.csv"
    args = [
        "paper",
        "--data",
        str(FIXTURE),
        "--config",
        str(FIXTURE / "fixture.toml"),
        "--symbols",
        "BTCUSDT",
        "--demo",
        "8",
        "--equity-out",
        str(equity),
        "--ledger",
        str(ledger),
    ]
    monkeypatch.setattr(sys, "argv", args)
    assert momentum_paper.main() == momentum_paper.main() == 0
    assert "(8 bars)" in capsys.readouterr().out

    report, summary = tmp_path / "report.md", tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review",
            "--equity",
            str(equity),
            "--ledger",
            str(ledger),
            "--initial-equity",
            "10000",
            "--out",
            str(report),
            "--json-out",
            str(summary),
        ],
    )
    assert sim_review_report.main() == 0
    data = json.loads(summary.read_text())
    assert data["equity"]["points"] == 8
    assert data["ledger"]["intents"] == 7
    assert data["equity"]["latest_equity"] == pytest.approx(10037.6193)
    assert report.is_file()


def test_review_reports_both_missing_paths_without_writing_output(monkeypatch, tmp_path, capsys):
    json_out = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review",
            "--equity",
            str(tmp_path / "equity.csv"),
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--json-out",
            str(json_out),
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        sim_review_report.main()
    error = capsys.readouterr().err
    assert "equity.csv" in error and "ledger.csv" in error
    assert not json_out.exists()
