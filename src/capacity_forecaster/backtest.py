"""Walk-forward backtest against the true crossing date.

The question that matters for procurement is not "how small is the error",
it is "did the order arrive before capacity ran out, without ordering
absurdly early?". Three ordering policies are replayed day by day on the
same data:

* ``forecaster``  - this project: order when the earliest plausible crossing
  (upper trend band) is within the lead time and confidence is at least medium.
* ``linear_90d``  - straight line through the last 90 days, same order rule.
* ``static_70``   - the common rule of thumb: order when utilization hits 70%.

An order placed on day ``t`` arrives on ``t + lead_days``. It is on time when
it arrives on or before the true crossing day.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pandas as pd

from .forecaster import CapacityForecaster
from .scenarios import SCENARIOS, Scenario, generate, true_crossing_day

MAX_PULL_DAYS = 90


@dataclass
class PolicyResult:
    scenario: str
    policy: str
    true_crossing_day: int | None
    order_day: int | None
    arrival_day: int | None
    margin_days: int | None  # positive = arrived early, negative = late

    @property
    def on_time(self) -> bool | None:
        if self.margin_days is None:
            return None
        return self.margin_days >= 0


def should_order(f, lead_days: int) -> bool:
    """Order when the *earliest plausible* crossing is within the lead time.

    Using the upper trend band instead of the point forecast makes the rule
    order a little earlier when the curve is uncertain, which is the safe side
    for procurement. Low-confidence forecasts never trigger an order.
    """
    if f.confidence == "low":
        return False
    if f.status == "breached":
        return True
    if f.threshold_date is None:
        return False
    early = f.threshold_date
    if f.threshold_date_earliest is not None:
        # Let uncertainty pull the order forward, but by at most MAX_PULL_DAYS:
        # a very wide band means "not enough data yet", not "order today".
        early = max(f.threshold_date_earliest, f.threshold_date - timedelta(days=MAX_PULL_DAYS))
    return (early - f.date).days - lead_days <= 7


def _arrival(order_day, lead):
    return None if order_day is None else order_day + lead


def run_scenario(scenario: str | Scenario, threshold: float = 85.0, lead_months: float = 10,
                 cycle_months: float = 12) -> tuple[list[PolicyResult], pd.DataFrame]:
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    name = sc.name
    df = generate(sc)
    truth = true_crossing_day(df, threshold)
    fc = CapacityForecaster(threshold, lead_months, cycle_months)
    lead = fc.lead_days

    rows = []
    order_fc = None
    for i, (d, u) in enumerate(zip(df["date"], df["utilization"], strict=True)):
        f = fc.tick(d, u)
        rows.append({
            "day": i,
            "predicted_days_to_threshold": f.days_until_threshold,
            "true_days_to_threshold": None if truth is None else truth - i,
            "confidence": f.confidence,
            "capacity_to_add_pct": f.capacity_to_add_pct,
            "safety_buffer_pct": f.safety_buffer_pct,
        })
        if order_fc is None and should_order(f, lead):
            order_fc = i
        if truth is not None and i > truth + 30:
            break

    order_lin = _linear_policy(df, threshold, lead, upto=len(rows))
    hits70 = np.flatnonzero(df["utilization"].to_numpy() >= 70)
    order_static = int(hits70[0]) if hits70.size else None

    results = []
    for policy, od in (("forecaster", order_fc), ("linear_90d", order_lin), ("static_70", order_static)):
        arr = _arrival(od, lead)
        margin = None if (arr is None or truth is None) else truth - arr
        results.append(PolicyResult(name, policy, truth, od, arr, margin))
    return results, pd.DataFrame(rows)


def _linear_policy(df: pd.DataFrame, threshold: float, lead: int, upto: int, window: int = 90):
    y = df["utilization"].to_numpy()
    for i in range(window, min(upto, len(y))):
        xs = np.arange(i - window, i + 1, dtype=float)
        b, a = np.polyfit(xs, y[i - window:i + 1], 1)
        if b <= 0:
            continue
        days_left = (threshold - (a + b * i)) / b
        if days_left - lead <= 7:
            return i
    return None


def horizon_error(traj: pd.DataFrame) -> pd.DataFrame:
    """Median absolute error of the predicted crossing date by true days remaining."""
    t = traj.dropna(subset=["predicted_days_to_threshold", "true_days_to_threshold"]).copy()
    t = t[t["true_days_to_threshold"] > 0]
    t["abs_err"] = (t["predicted_days_to_threshold"] - t["true_days_to_threshold"]).abs()
    bins = [0, 90, 180, 300, 450, 600, 10_000]
    labels = ["0-90", "90-180", "180-300", "300-450", "450-600", "600+"]
    t["horizon"] = pd.cut(t["true_days_to_threshold"], bins=bins, labels=labels)
    return t.groupby("horizon", observed=True)["abs_err"].median().round(0).to_frame("median_abs_error_days")


def run_all(threshold: float = 85.0, lead_months: float = 10, cycle_months: float = 12) -> pd.DataFrame:
    out = []
    for name in SCENARIOS:
        res, _ = run_scenario(name, threshold, lead_months, cycle_months)
        for r in res:
            out.append({"scenario": r.scenario, "policy": r.policy,
                        "true_crossing_day": r.true_crossing_day, "order_day": r.order_day,
                        "margin_days": r.margin_days, "on_time": r.on_time})
    return pd.DataFrame(out)


def run_monte_carlo(n_seeds: int = 30, scenarios=("warning", "crisis", "step", "noisy"),
                    threshold: float = 85.0, lead_months: float = 10,
                    cycle_months: float = 12) -> pd.DataFrame:
    """Re-run each scenario with ``n_seeds`` different noise draws.

    Returns one row per scenario and policy: share of orders that arrived on
    time, median and worst margin (days of slack before the true crossing).
    """
    rows = []
    for name in scenarios:
        base = SCENARIOS[name]
        for seed in range(n_seeds):
            res, _ = run_scenario(replace(base, seed=1000 + seed), threshold, lead_months, cycle_months)
            for r in res:
                rows.append({"scenario": name, "policy": r.policy, "margin_days": r.margin_days,
                             "on_time": bool(r.on_time)})
    df = pd.DataFrame(rows)
    return (df.groupby(["scenario", "policy"], sort=False)
              .agg(on_time_rate=("on_time", "mean"),
                   median_margin_days=("margin_days", "median"),
                   worst_margin_days=("margin_days", "min"))
              .reset_index())
