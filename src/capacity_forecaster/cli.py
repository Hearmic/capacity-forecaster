"""Command line interface.

    capacity-forecast forecast data.csv            # forecast from your own data
    capacity-forecast demo --out demo/             # synthetic scenarios + charts
    capacity-forecast backtest --seeds 30          # walk-forward evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .forecaster import CapacityForecaster


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--threshold", type=float, default=85.0, help="utilization %% that counts as full (default 85)")
    p.add_argument("--lead-months", type=float, default=10, help="procurement lead time in months (default 10)")
    p.add_argument("--cycle-months", type=float, default=12, help="months an order must last (default 12)")


def _model(a) -> CapacityForecaster:
    return CapacityForecaster(a.threshold, a.lead_months, a.cycle_months)


def cmd_forecast(a) -> int:
    df = pd.read_csv(a.csv)
    for col in (a.date_col, a.util_col):
        if col not in df.columns:
            sys.exit(f"column '{col}' not found; columns are: {', '.join(df.columns)}")
    df[a.date_col] = pd.to_datetime(df[a.date_col])
    df = df.sort_values(a.date_col).dropna(subset=[a.util_col])
    fc = _model(a)
    last = fc.fit(df[a.date_col], df[a.util_col])
    if a.json:
        print(json.dumps(last.to_dict(), indent=2))
    else:
        _print_summary(last)
    if a.chart or a.html:
        from . import plots
        plot_df = df.rename(columns={a.date_col: "date", a.util_col: "utilization"})
        if a.chart:
            plots.dashboard(fc, plot_df, f"Capacity forecast: {Path(a.csv).stem}", a.chart)
            print(f"chart -> {a.chart}")
        if a.html:
            plots.interactive_dashboard(fc, plot_df, f"Capacity forecast: {Path(a.csv).stem}", a.html)
            print(f"interactive chart -> {a.html}")
    return 0


def _print_summary(f) -> None:
    print(f"As of {f.date} ({f.n_readings} readings, {f.method} model, {f.confidence} confidence)")
    print(f"  utilization now          {f.utilization:.1f}%")
    if f.velocity is not None:
        print(f"  growth                   {f.velocity * 30:+.2f} pts/month")
    if f.threshold_date:
        print(f"  reaches threshold        {f.threshold_date}  (in {f.days_until_threshold} days)")
        when = (f"OVERDUE by {-f.days_until_procurement} days" if f.overdue
                else f"in {f.days_until_procurement} days")
        print(f"  order hardware by        {f.procurement_deadline}  ({when})")
    else:
        print("  reaches threshold        not within the forecast horizon")
    if f.capacity_to_add_pct is not None:
        print(f"  capacity to add          +{f.capacity_to_add_pct:.0f}%  "
              f"(includes {f.safety_buffer_pct:.1f} pt safety buffer)")
    print(f"  status                   {f.status.upper()}")


def cmd_demo(a) -> int:
    from . import plots
    from .scenarios import SCENARIOS, generate, true_crossing_day

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, sc in SCENARIOS.items():
        df = generate(sc)
        truth = true_crossing_day(df, a.threshold)
        cut = df.iloc[: a.days] if a.days else df.iloc[: (truth or len(df)) - 330]
        fc = _model(a)
        last = fc.fit(cut["date"], cut["utilization"])
        cut[["date", "utilization"]].to_csv(out / f"{name}.csv", index=False)
        plots.dashboard(fc, cut, f"{name.title()} scenario: {sc.description}", str(out / f"{name}.png"), truth)
        print(f"{name:8s} status={last.status:9s} order_by={last.procurement_deadline} full_on={last.threshold_date}")
    print(f"wrote CSVs and charts to {out}/")
    return 0


def cmd_backtest(a) -> int:
    from .backtest import run_monte_carlo

    mc = run_monte_carlo(a.seeds, threshold=a.threshold, lead_months=a.lead_months, cycle_months=a.cycle_months)
    mc["on_time_rate"] = (mc["on_time_rate"] * 100).round(0).astype(int).astype(str) + "%"
    print(mc.to_string(index=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="capacity-forecast", description="Forecast when to order more capacity.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("forecast", help="forecast from a CSV of daily readings")
    f.add_argument("csv")
    f.add_argument("--date-col", default="date")
    f.add_argument("--util-col", default="utilization")
    f.add_argument("--json", action="store_true", help="print the forecast as JSON")
    f.add_argument("--chart", help="save a PNG dashboard to this path")
    f.add_argument("--html", help="save an interactive HTML dashboard (needs plotly)")
    _add_model_args(f)
    f.set_defaults(func=cmd_forecast)

    d = sub.add_parser("demo", help="generate synthetic scenarios, forecasts and charts")
    d.add_argument("--out", default="demo")
    d.add_argument("--days", type=int, default=None,
                   help="days of history to show (default: just before the order date)")
    _add_model_args(d)
    d.set_defaults(func=cmd_demo)

    b = sub.add_parser("backtest", help="walk-forward backtest against two baselines")
    b.add_argument("--seeds", type=int, default=30)
    _add_model_args(b)
    b.set_defaults(func=cmd_backtest)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
