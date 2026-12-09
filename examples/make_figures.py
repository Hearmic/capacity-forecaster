"""Regenerate every chart and table in the README.

    python examples/make_figures.py            # ~1 minute
"""

from pathlib import Path

from capacity_forecaster import CapacityForecaster, generate, plots
from capacity_forecaster.backtest import run_monte_carlo, run_scenario
from capacity_forecaster.scenarios import SCENARIOS, true_crossing_day

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
THRESHOLD = 85

# 1. Dashboards: the forecast a team would see shortly before the order date.
for name in ("warning", "crisis"):
    df = generate(name)
    truth = true_crossing_day(df, THRESHOLD)
    cut = df.iloc[: truth - 330]
    fc = CapacityForecaster(THRESHOLD)
    fc.fit(cut["date"], cut["utilization"])
    plots.dashboard(fc, cut, f"{name.title()} scenario: {SCENARIOS[name].description}",
                    str(IMG / f"dashboard_{name}.png"), truth)

# 2. Convergence: how the predicted crossing tightens as history accumulates.
results, traj = run_scenario("warning", THRESHOLD)
fc_res = next(r for r in results if r.policy == "forecaster")
plots.convergence(traj, fc_res.true_crossing_day, CapacityForecaster().lead_days, fc_res.order_day,
                  "Predicted vs true days until full (warning scenario)", str(IMG / "convergence.png"))

# 3. Monte Carlo backtest against two baselines.
mc = run_monte_carlo(n_seeds=30, threshold=THRESHOLD)
plots.margins(mc, str(IMG / "backtest_margins.png"))

table = mc.copy()
table["on_time_rate"] = (table["on_time_rate"] * 100).round(0).astype(int).astype(str) + "%"
(ROOT / "docs" / "backtest.md").write_text(
    "# Backtest results\n\n30 noise draws per scenario, threshold 85%, 10-month lead time.\n\n"
    + table.to_markdown(index=False) + "\n")
print(table.to_string(index=False))
