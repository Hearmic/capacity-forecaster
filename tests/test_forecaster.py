from datetime import date, timedelta

import numpy as np
import pytest

from capacity_forecaster import CapacityForecaster, generate
from capacity_forecaster.backtest import run_scenario
from capacity_forecaster.cli import main

START = date(2025, 1, 1)


def feed(fc, values, start=START):
    f = None
    for i, u in enumerate(values):
        f = fc.tick(start + timedelta(days=i), u)
    return f


def quadratic(days, u0=30.0, v=0.05, a=0.0002):
    t = np.arange(days, dtype=float)
    return u0 + v * t + 0.5 * a * t ** 2


def exact_crossing(u0, v, a, threshold):
    return (-v + np.sqrt(v * v - 2 * a * (u0 - threshold))) / a


def test_exact_quadratic_crossing_date():
    fc = CapacityForecaster(threshold=85, procurement_lead_months=10)
    f = feed(fc, quadratic(300))
    expected = exact_crossing(30, 0.05, 0.0002, 85)  # day index of the crossing
    assert f.method == "polynomial"
    assert abs((f.threshold_date - START).days - expected) <= 1
    assert f.acceleration == pytest.approx(0.0002, rel=1e-3)


def test_procurement_deadline_is_crossing_minus_lead_time():
    fc = CapacityForecaster(procurement_lead_months=10)
    f = feed(fc, quadratic(300))
    assert (f.threshold_date - f.procurement_deadline).days == fc.lead_days
    assert f.days_until_procurement == f.days_until_threshold - fc.lead_days


def test_flat_series_never_crosses():
    fc = CapacityForecaster()
    f = feed(fc, np.full(200, 40.0) + np.random.default_rng(0).normal(0, 0.5, 200))
    assert f.threshold_date is None
    assert f.status == "ok"


def test_declining_series_never_crosses():
    f = feed(CapacityForecaster(), np.linspace(70, 40, 200))
    assert f.threshold_date is None


def test_breached_when_already_over_threshold():
    f = feed(CapacityForecaster(threshold=80), np.linspace(60, 90, 120))
    assert f.status == "breached"
    assert f.days_until_threshold == 0


def test_noise_widens_safety_buffer():
    rng = np.random.default_rng(1)
    base = quadratic(300, v=0.03, a=0.0001)
    calm = feed(CapacityForecaster(), base + rng.normal(0, 0.5, 300))
    loud = feed(CapacityForecaster(), base + rng.normal(0, 4.0, 300))
    assert loud.safety_buffer_pct > calm.safety_buffer_pct


def test_short_noisy_history_has_low_confidence():
    rng = np.random.default_rng(2)
    f = feed(CapacityForecaster(), quadratic(40) + rng.normal(0, 3, 40))
    assert f.confidence == "low"


def test_spurious_curvature_falls_back_to_linear():
    rng = np.random.default_rng(3)
    f = feed(CapacityForecaster(), np.linspace(30, 33, 60) + rng.normal(0, 2, 60))
    assert f.acceleration == 0.0


def test_cold_start_uses_kinematic_model():
    f = feed(CapacityForecaster(min_fit_points=14), [30, 30.2, 30.5, 30.9, 31.4])
    assert f.method == "kinematic"


def test_rejects_out_of_order_dates():
    fc = CapacityForecaster()
    fc.tick(date(2025, 1, 2), 30)
    with pytest.raises(ValueError):
        fc.tick(date(2025, 1, 1), 31)


def test_accepts_gaps_in_dates():
    fc = CapacityForecaster()
    vals = quadratic(400)
    f = None
    for i in range(0, 400, 3):  # one reading every three days
        f = fc.tick(START + timedelta(days=i), vals[i])
    assert abs((f.threshold_date - START).days - exact_crossing(30, 0.05, 0.0002, 85)) <= 3


def test_capacity_covers_supply_cycle():
    fc = CapacityForecaster(threshold=85, supply_cycle_months=12)
    f = feed(fc, quadratic(300))
    # Utilization at the end of the cycle, divided by the new capacity, must sit at or under the threshold.
    assert (f.projected_util_at_cycle_end + f.safety_buffer_pct) / (1 + f.capacity_to_add_pct / 100) <= 85 + 1e-6


def test_backtest_orders_on_time_in_crisis():
    results, _ = run_scenario("crisis")
    fc = next(r for r in results if r.policy == "forecaster")
    static = next(r for r in results if r.policy == "static_70")
    assert fc.on_time
    assert not static.on_time


def test_generate_is_reproducible():
    assert generate("warning").equals(generate("warning"))


def test_cli_forecast_json(tmp_path, capsys):
    df = generate("warning").iloc[:400]
    path = tmp_path / "util.csv"
    df[["date", "utilization"]].to_csv(path, index=False)
    assert main(["forecast", str(path), "--json"]) == 0
    out = capsys.readouterr().out
    assert '"threshold_date"' in out and '"status"' in out
