"""Synthetic utilization series with a known ground truth.

Real capacity data is rarely public, so the project ships reproducible
scenarios. Each one returns the noisy daily readings *and* the noise-free
trend, which lets the backtest score forecasts against the true crossing date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    start_util: float  # % on day 0
    velocity: float  # % per day on day 0
    acceleration: float  # % per day^2
    noise_sd: float = 1.2  # daily measurement noise, %
    weekly_amp: float = 2.0  # weekday/weekend swing, %
    step_day: int | None = None  # day of a one-off load jump (e.g. a migration)
    step_size: float = 0.0
    days: int = 1100
    seed: int = 7


SCENARIOS: dict[str, Scenario] = {
    "steady": Scenario(
        "steady", "Slow, almost linear growth; crossing is years away.",
        start_util=30, velocity=0.020, acceleration=0.000010, seed=1),
    "warning": Scenario(
        "warning", "Moderate, accelerating growth; procurement is due within the year.",
        start_util=32, velocity=0.025, acceleration=0.000080, seed=2),
    "crisis": Scenario(
        "crisis", "Aggressive acceleration; a static rule orders too late.",
        start_util=30, velocity=0.020, acceleration=0.000160, seed=3),
    "step": Scenario(
        "step", "Warning-like growth plus a sudden +8% jump when a big client is onboarded.",
        start_util=30, velocity=0.025, acceleration=0.000070, step_day=420, step_size=8.0, seed=4),
    "noisy": Scenario(
        "noisy", "Warning-like growth with three times the daily noise.",
        start_util=32, velocity=0.025, acceleration=0.000080, noise_sd=3.6, weekly_amp=4.0, seed=5),
}


def generate(scenario: Scenario | str, start: date = date(2024, 1, 1)) -> pd.DataFrame:
    """Daily readings with columns ``date``, ``utilization`` and ``trend``."""
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    rng = np.random.default_rng(sc.seed)
    t = np.arange(sc.days, dtype=float)
    trend = sc.start_util + sc.velocity * t + 0.5 * sc.acceleration * t ** 2
    if sc.step_day is not None:
        trend = trend + np.where(t >= sc.step_day, sc.step_size, 0.0)
    dates = [start + timedelta(days=int(i)) for i in t]
    weekday = np.array([d.weekday() for d in dates])
    seasonal = np.where(weekday >= 5, -sc.weekly_amp, sc.weekly_amp * 0.4)
    util = trend + seasonal + rng.normal(0, sc.noise_sd, sc.days)
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "utilization": np.clip(util, 0, 100).round(2),
        "trend": trend.round(4),
    })


def true_crossing_day(df: pd.DataFrame, threshold: float) -> int | None:
    """Index of the first day the noise-free trend reaches ``threshold``."""
    hit = np.flatnonzero(df["trend"].to_numpy() >= threshold)
    return int(hit[0]) if hit.size else None
