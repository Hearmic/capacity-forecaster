[![CI](https://github.com/Hearmic/capacity-forecaster/actions/workflows/ci.yml/badge.svg)](https://github.com/Hearmic/capacity-forecaster/actions/workflows/ci.yml)

# capacity-forecaster

**Know when to order more servers before you run out of room.**

New hardware can take ten months to arrive. If you wait until your servers look full,
it is already too late. `capacity-forecaster` reads one utilization number per day,
learns how fast usage is growing and whether that growth is speeding up, and answers
three questions every day:

1. **When will we be full?** The date utilization crosses your threshold (85% by default).
2. **When must we order?** That date minus your procurement lead time.
3. **How much should we buy?** Enough to last the next supply cycle, plus a safety buffer
   that grows when the data is noisy or the trend is uncertain.

![Forecast dashboard for the warning scenario](docs/img/dashboard_warning.png)

## Does it work?

The test that matters is simple: **did the hardware arrive before capacity ran out?**
I replayed five growth scenarios day by day, 30 times each with different random noise,
and compared three ways of deciding when to order:

| Policy | How it decides | On-time orders |
|---|---|---|
| **This forecaster** | Curved trend fitted to all history, with an uncertainty band | **120 / 120** |
| Linear trend | Straight line through the last 90 days | 54 / 120 |
| Rule of thumb | Order when utilization reaches 70% | 4 / 120 |

![Backtest: days of slack before capacity ran out](docs/img/backtest_margins.png)

It did not over-order to get those results: the median order arrived 27 to 116 days before the
crossing, depending on the scenario. In the slow-growth `steady` scenario it placed no order at all,
because none was due. Full table: [docs/backtest.md](docs/backtest.md).

The straight-line method fails because it misses acceleration: growth that speeds up
makes a straight line promise more time than you have. The 70% rule fails because 70% means
something very different when you're growing 1 point a month versus 4.

## How it works

Every day, `tick(date, utilization)`:

1. **Fits a curve.** Least-squares degree-2 polynomial, `U(t) = c + v·t + ½·a·t²`, over all history.
   That is a constant-acceleration model: velocity `v` is growth per day, acceleration `a` is how fast
   that growth is changing.
2. **Keeps the curve only if it's real.** The acceleration term is kept only if its t-statistic exceeds 3;
   otherwise the model falls back to a straight line. Short, noisy histories produce fake curvature that
   explodes when extrapolated two years out, and this check stops that.
3. **Finds the crossing.** Solves `U(t) = threshold` for the first future root (closed form, refined with
   Brent's method). The order deadline is that date minus the lead time.
4. **Finds the earliest plausible crossing.** Adds the parameter-uncertainty band
   (`z·√(JΣJᵀ)`, from the fit's covariance matrix) to the curve and finds where *that* crosses.
   The order rule uses this date, so uncertainty makes it order earlier, which is the safe direction.
5. **Rates its own confidence.** Confidence depends on how far it is extrapolating compared with
   how much history it has: forecasting 800 days ahead from 60 days of data is "low", and low-confidence
   forecasts never trigger an order.
6. **Sizes the order.** The purchase must keep utilization under the threshold until the *next* delivery,
   one supply cycle after this one arrives. The safety buffer is the one-sided 95% prediction interval
   at that point, so it covers both daily noise and the uncertainty of the trend itself, instead of a flat 10%.
7. **Cold start.** With fewer than 14 readings it uses a kinematic estimate from smoothed (EWMA)
   day-over-day velocity and acceleration, and labels it low confidence.

![Predicted vs true days until full](docs/img/convergence.png)

The chart above shows step 2 in action. For the first 300 days the growth looks linear, so the model
(correctly flagged as low confidence) predicts a crossing three to four years out. Once the acceleration
becomes statistically clear, the prediction snaps onto the true value and tracks it within a few days.
The order goes out on day 550, about 30 days earlier than the bare minimum.

## Quick start

```bash
pip install -e .                      # or: pip install -e ".[interactive,dev]"

capacity-forecast forecast examples/sample_utilization.csv
```

```
As of 2025-07-04 (551 readings, polynomial model, high confidence)
  utilization now          58.6%
  growth                   +2.08 pts/month
  reaches threshold        2026-05-30  (in 330 days)
  order hardware by        2025-07-30  (in 26 days)
  capacity to add          +55%  (includes 5.7 pt safety buffer)
  status                   PLAN
```

Your CSV needs a date column and a utilization column (percent). Options:

```bash
capacity-forecast forecast data.csv --date-col day --util-col cpu_pct \
    --threshold 80 --lead-months 6 --cycle-months 12 \
    --chart forecast.png --html forecast.html --json
capacity-forecast demo --out demo/        # synthetic scenarios with charts
capacity-forecast backtest --seeds 30     # rerun the evaluation
```

As a library:

```python
from capacity_forecaster import CapacityForecaster

fc = CapacityForecaster(threshold=85, procurement_lead_months=10, supply_cycle_months=12)
for day, util in readings:              # stream daily readings
    f = fc.tick(day, util)

print(f.status, f.procurement_deadline, f.capacity_to_add_pct)
fc.predict([30, 90, 180])               # utilization 30/90/180 days ahead
```

## Project layout

```
src/capacity_forecaster/
  forecaster.py   streaming model: fit, crossing, deadline, buffer, confidence
  scenarios.py    reproducible synthetic data with known ground truth
  backtest.py     walk-forward replay vs two baselines, Monte Carlo over noise
  plots.py        dashboard, convergence and backtest charts (Matplotlib, Plotly)
  cli.py          `capacity-forecast` command
tests/            15 pytest tests (exact crossings, edge cases, CLI)
examples/         sample CSV and the script that regenerates every chart here
```

## Limitations

- **Synthetic evaluation.** Real capacity data is rarely public, so the backtest uses generated
  series with a known true crossing. The generator's trend is quadratic (plus weekly seasonality,
  noise and one-off jumps), which suits this model. Real workloads with seasonality longer than a week,
  or growth that slows down, need checking before trusting the dates.
- **One resource at a time.** CPU, memory and storage are forecast separately. The real deadline is
  whichever runs out first.
- **Step changes.** A large one-off jump (a big new client) is absorbed into the curve over time
  rather than modelled as a level shift. In the `step` scenario the forecaster still ordered on time,
  but earlier than needed.

## Development

```bash
pip install -e ".[dev,interactive]"
pytest                                # tests
ruff check .                          # lint
python examples/make_figures.py       # regenerate charts and docs/backtest.md
```

MIT licensed. Built by [Grigoriy Adamenko](https://github.com/Hearmic).
