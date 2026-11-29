"""Shared momentum validation and charting for covered market windows."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from rayn_strategy.backtest import BacktestResult, Candle, load_candles, normalize_timestamp
from rayn_strategy.config import load_config, load_raw_config
from rayn_strategy.momentum import MomentumConfig, MomentumEngine
from rayn_strategy.paths import REPO_ROOT
from rayn_strategy.symbols import parse_symbols

CYCLES = (
    ("2021", "2021-01-01", "2022-01-01"),
    ("2022", "2022-01-01", "2023-01-01"),
    ("2023", "2023-01-01", "2024-01-01"),
    ("2024–2025", "2024-01-01", "2025-10-13"),
    ("Full period", "2021-01-01", "2025-10-13"),
)


def check_coverage(data: dict[str, list[Candle]], start: str, end: str, interval: timedelta) -> None:
    """Require every symbol to contain the expected bar opens in [start, end)."""
    first, stop = datetime.fromisoformat(start), datetime.fromisoformat(end)
    if first >= stop:
        raise ValueError("start must be before end")
    problems = []
    for symbol, candles in data.items():
        expected = first
        for candle in (row for row in candles if start <= row.timestamp < end):
            actual = datetime.fromisoformat(candle.timestamp)
            if actual != expected:
                problems.append(f"{symbol}: expected {expected.isoformat()}, found {actual.isoformat()}")
                break
            expected += interval
        else:
            if expected < stop:
                problems.append(f"{symbol}: missing bar at {expected.isoformat()}")
    if problems:
        raise ValueError(f"Incomplete coverage for {start} to {end}: " + "; ".join(problems))


def print_row(label: str, result: BacktestResult) -> None:
    roi = result.final_equity / result.initial_equity - 1
    wins = [trade.pnl for trade in result.trades if trade.pnl > 0]
    losses = [trade.pnl for trade in result.trades if trade.pnl <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    win_rate = len(wins) / len(result.trades) if result.trades else 0.0
    exposed = sum(point.open_notional > 0 for point in result.equity_curve)
    exposure = exposed / len(result.equity_curve) if result.equity_curve else 0.0
    print(
        f"{label:15} ROI={roi:+8.1%}  maxDD={result.max_drawdown_pct:5.1%}  trades={len(result.trades):4}  "
        f"win%={win_rate:4.0%}  W/L={avg_win / -avg_loss if avg_loss else 0:4.1f}  in-market={exposure:4.0%}"
    )


def render_chart(path: Path, result: BacktestResult, *, config: str, symbols: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = result.equity_curve
    if not points:
        raise ValueError("no equity bars to chart")
    dates = [datetime.fromisoformat(point.timestamp) for point in points]
    roi = [(point.marked_equity / result.initial_equity - 1) * 100 for point in points]
    final_roi = result.final_equity / result.initial_equity - 1
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, roi, color="#156766")
    ax.axhline(0, color="#888", linestyle="--", linewidth=0.7)
    ax.set_title(
        f"{config} · {', '.join(symbols)}\n"
        f"{dates[0]:%Y-%m-%d %H:%M} – {dates[-1]:%Y-%m-%d %H:%M} UTC · "
        f"ROI {final_roi:+.1%} · max drawdown {result.max_drawdown_pct:.1%} · {len(result.trades)} trades"
    )
    ax.set_ylabel("Marked account ROI (%)")
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Chart: {path}")


def main(
    *,
    default_config: str = "config.rayn-momentum.toml",
    default_chart: Path | None = None,
    default_recent: Path | None = None,
    full_only: bool = False,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data_multicycle")
    parser.add_argument("--symbols", type=parse_symbols, default="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT")
    parser.add_argument("--start", help="UTC start (inclusive), paired with --end")
    parser.add_argument("--end", help="UTC end (exclusive), paired with --start")
    parser.add_argument("--interval-minutes", type=int, default=60)
    parser.add_argument("--chart", type=Path, default=default_chart)
    parser.add_argument("--recent-data", type=Path)
    args = parser.parse_args()
    if (args.start is None) != (args.end is None) or args.interval_minutes <= 0:
        parser.error("pair --start with --end and use a positive --interval-minutes")

    try:
        cfg = load_config(args.config)
        # Compare peak-to-trough drawdown with the same account-level halt threshold across windows.
        cfg = replace(cfg, risk=replace(cfg.risk, max_account_drawdown_pct=0.99))
        momentum = MomentumConfig(**load_raw_config(args.config)["momentum"])
        interval = timedelta(minutes=args.interval_minutes)
        data = {symbol: load_candles(args.data / f"{symbol}.csv") for symbol in args.symbols}
        cycles = (("Requested", args.start, args.end),) if args.start else CYCLES[-1:] if full_only else CYCLES
        windows = [(label, normalize_timestamp(start), normalize_timestamp(end)) for label, start, end in cycles]
        # The last window covers the entire requested range, including each sub-window.
        check_coverage(data, windows[-1][1], windows[-1][2], interval)
        datasets = [(args.data, data, windows)]
        recent_dir = args.recent_data or default_recent
        if recent_dir is not None and (
            args.recent_data is not None or all((recent_dir / f"{s}.csv").is_file() for s in args.symbols)
        ):
            recent = {symbol: load_candles(recent_dir / f"{symbol}.csv") for symbol in args.symbols}
            if any(not candles for candles in recent.values()):
                raise ValueError(f"Empty recent market data in {recent_dir}")
            start = max(candles[0].timestamp for candles in recent.values())
            end = (
                datetime.fromisoformat(min(candles[-1].timestamp for candles in recent.values())) + interval
            ).isoformat()
            check_coverage(recent, start, end, interval)
            datasets.append((recent_dir, recent, [("Recent", start, end)]))

        print(f"{args.config} · {', '.join(args.symbols)} · {args.interval_minutes}-minute bars")
        for data_dir, candles, periods in datasets:
            for label, start, end in periods:
                result = MomentumEngine(
                    config=cfg,
                    mom=momentum,
                    symbols=args.symbols,
                    data_dir=data_dir,
                    preloaded_data=candles,
                    entry_start=start,
                    run_end=end,
                ).run()
                # Earlier bars warm the indicators and are outside the reported window.
                result.equity_curve = [point for point in result.equity_curve if point.timestamp >= start]
                print(f"{start} ≤ bar < {end}")
                print_row(label, result)
                if args.chart is not None and (label, start, end) == windows[-1]:
                    render_chart(args.chart, result, config=Path(args.config).stem, symbols=args.symbols)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0
