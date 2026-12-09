"""Streaming capacity forecaster.

Feed one utilization reading per day with :meth:`CapacityForecaster.tick`.
Each call refits a degree-2 polynomial (constant-acceleration growth) to all
readings so far and answers three procurement questions:

1. When will utilization cross the threshold?           -> ``threshold_date``
2. When is the last day to place the hardware order?    -> ``procurement_deadline``
3. How much capacity should that order add?             -> ``capacity_to_add_pct``

The safety buffer on the order is not a fixed percentage. It is the one-sided
prediction interval at the end of the next supply cycle, so it widens when the
data is noisy, when there is little history, and when the growth curve itself
is uncertain.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
from scipy.optimize import brentq

DAYS_PER_MONTH = 30.4375


@dataclass
class Forecast:
    """Result of one :meth:`CapacityForecaster.tick` call."""

    date: date
    utilization: float
    n_readings: int
    method: str  # "insufficient data" | "kinematic" | "polynomial"
    confidence: str  # "none" | "low" | "medium" | "high"
    velocity: float | None = None  # % per day
    acceleration: float | None = None  # % per day^2
    rmse: float | None = None
    threshold_date: date | None = None
    threshold_date_earliest: date | None = None  # crossing of the upper trend band
    procurement_deadline: date | None = None
    days_until_threshold: int | None = None
    days_until_procurement: int | None = None
    overdue: bool = False
    projected_util_at_cycle_end: float | None = None
    safety_buffer_pct: float | None = None
    capacity_to_add_pct: float | None = None
    status: str = "ok"  # "ok" | "plan" | "order now" | "overdue" | "breached"
    coeffs: tuple | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("coeffs")
        for k, v in d.items():
            if isinstance(v, (date, datetime)):
                d[k] = v.isoformat()
            elif isinstance(v, float):
                d[k] = round(v, 4)
        return d


class CapacityForecaster:
    """Kinematic / degree-2 polynomial capacity forecaster.

    Parameters
    ----------
    threshold:
        Utilization (%) at which capacity is considered exhausted.
    procurement_lead_months:
        Months between placing an order and the hardware being usable.
    supply_cycle_months:
        Months the purchased capacity must last before the next delivery.
    ewma_lambda:
        Smoothing for the cold-start velocity/acceleration (0 = slow, 1 = raw).
    min_accel_t:
        t-statistic the acceleration term needs before it is kept; below it
        the fit falls back to a straight line.
    min_fit_points:
        Readings required before switching from the kinematic cold-start
        model to the polynomial fit.
    confidence_z:
        z-score for the one-sided safety buffer (1.645 = 95%).
    horizon_days:
        How far ahead to search for a threshold crossing.
    plan_window_days:
        Status becomes "plan" when the order deadline is this close.
    """

    def __init__(
        self,
        threshold: float = 85.0,
        procurement_lead_months: float = 10,
        supply_cycle_months: float = 12,
        ewma_lambda: float = 0.25,
        min_fit_points: int = 14,
        confidence_z: float = 1.645,
        horizon_days: int = 5 * 365,
        min_accel_t: float = 3.0,
        plan_window_days: int = 90,
    ):
        if not 0 < threshold <= 100:
            raise ValueError("threshold must be in (0, 100]")
        if not 0 < ewma_lambda <= 1:
            raise ValueError("ewma_lambda must be in (0, 1]")
        self.threshold = float(threshold)
        self.lead_days = int(round(procurement_lead_months * DAYS_PER_MONTH))
        self.cycle_days = int(round(supply_cycle_months * DAYS_PER_MONTH))
        self.lam = float(ewma_lambda)
        self.min_fit_points = max(int(min_fit_points), 4)
        self.z = float(confidence_z)
        self.horizon_days = int(horizon_days)
        self.min_accel_t = float(min_accel_t)
        self.plan_window_days = int(plan_window_days)

        self._t0: date | None = None
        self._x: list[float] = []
        self._y: list[float] = []
        self._v: float | None = None
        self._a: float | None = None
        self.history: list[Forecast] = []

    # ------------------------------------------------------------------ API

    def tick(self, day: date | datetime | str, utilization: float) -> Forecast:
        """Ingest one daily reading and return the updated forecast."""
        day = _as_date(day)
        u = float(utilization)
        if not math.isfinite(u):
            raise ValueError("utilization must be a finite number")
        if self._t0 is None:
            self._t0 = day
        x = float((day - self._t0).days)
        if self._x and x <= self._x[-1]:
            raise ValueError(f"readings must be in increasing date order ({day})")

        self._update_ewma(x, u)
        self._x.append(x)
        self._y.append(u)

        n = len(self._x)
        if n >= self.min_fit_points:
            fc = self._polynomial_forecast(day, x, u)
        elif n >= 3:
            fc = self._kinematic_forecast(day, x, u)
        else:
            fc = Forecast(day, u, n, "insufficient data", "none")
        fc.status = self._status(fc)
        self.history.append(fc)
        return fc

    def fit(self, dates, utilizations) -> Forecast:
        """Feed a whole series and return the latest forecast."""
        fc = None
        for d, u in zip(dates, utilizations, strict=False):
            fc = self.tick(d, u)
        if fc is None:
            raise ValueError("no readings given")
        return fc

    def predict(self, days_ahead) -> np.ndarray:
        """Point forecast of utilization ``days_ahead`` days after the last reading."""
        fc = self.history[-1]
        if fc.coeffs is None:
            raise RuntimeError("not enough data for a forecast yet")
        x = self._x[-1] + np.asarray(days_ahead, dtype=float)
        return np.polyval(fc.coeffs, x)

    # ------------------------------------------------------------ internals

    def _update_ewma(self, x: float, u: float) -> None:
        if not self._x:
            return
        dt = x - self._x[-1]
        raw_v = (u - self._y[-1]) / dt
        prev_v = self._v
        self._v = raw_v if prev_v is None else self.lam * raw_v + (1 - self.lam) * prev_v
        if prev_v is not None:
            raw_a = (self._v - prev_v) / dt
            self._a = raw_a if self._a is None else self.lam * raw_a + (1 - self.lam) * self._a

    def _kinematic_forecast(self, day: date, x: float, u: float) -> Forecast:
        """Cold start: U(t) = U0 + v t + a t^2 / 2 from smoothed derivatives."""
        v, a = self._v or 0.0, self._a or 0.0
        coeffs = (a / 2, v - a * x, u - v * x + a * x * x / 2)
        fc = Forecast(day, u, len(self._x), "kinematic", "low", velocity=v, acceleration=a)
        fc.coeffs = coeffs
        self._fill_dates(fc, coeffs, x, u)
        return fc

    def _polynomial_forecast(self, day: date, x: float, u: float) -> Forecast:
        xs, ys = np.asarray(self._x), np.asarray(self._y)
        n = len(xs)
        # Centre x for numerical stability; convert back afterwards.
        xm = xs.mean()
        cc, cov = np.polyfit(xs - xm, ys, 2, cov="unscaled")
        resid = ys - np.polyval(cc, xs - xm)
        dof = max(n - 3, 1)
        s2 = float(resid @ resid) / dof
        cov = cov * s2
        # Model selection: keep the acceleration term only if it is
        # statistically distinguishable from zero; otherwise a short noisy
        # history produces fake curvature that explodes when extrapolated.
        t_acc = abs(cc[0]) / math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else float("inf")
        if t_acc < self.min_accel_t:
            lc, lcov = np.polyfit(xs - xm, ys, 1, cov="unscaled")
            resid = ys - np.polyval(lc, xs - xm)
            s2 = float(resid @ resid) / max(n - 2, 1)
            cc = np.array([0.0, lc[0], lc[1]])
            cov = np.zeros((3, 3))
            cov[1:, 1:] = lcov * s2
        rmse = math.sqrt(s2)
        coeffs = _uncentre(cc, xm)

        v = float(np.polyval(np.polyder(coeffs), x))
        a = float(2 * coeffs[0])
        fc = Forecast(day, u, n, "polynomial", "low",
                      velocity=v, acceleration=a, rmse=rmse)
        fc.coeffs = tuple(float(c) for c in coeffs)

        # The trend is anchored on the fitted curve, not on today's noisy reading.
        self._fill_dates(fc, coeffs, x, float(np.polyval(coeffs, x)))
        fc.confidence = _confidence(xs[-1] - xs[0], fc.days_until_threshold, rmse)

        # Earliest plausible crossing: where the upper band of the trend
        # (parameter uncertainty only, not daily noise) reaches the threshold.
        grid = x + np.arange(0, self.horizon_days + 1, dtype=float)
        J = np.stack([(grid - xm) ** 2, grid - xm, np.ones_like(grid)], axis=1)
        band = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", J, cov, J), 0, None))
        above = np.flatnonzero(np.polyval(coeffs, grid) + self.z * band >= self.threshold)
        if above.size:
            k = int(above[0])
            fc.threshold_date_earliest = fc.date + timedelta(days=int(k))

        # Capacity sizing: the order must cover one full supply cycle after delivery.
        # Ordered on the deadline it arrives at the crossing; if we're late it arrives lead_days from now.
        if fc.days_until_threshold is not None:
            delivery_x = x + max(fc.days_until_threshold, self.lead_days)
        else:
            delivery_x = x + self.lead_days
        end_x = delivery_x + self.cycle_days
        u_end = float(np.polyval(coeffs, end_x))
        J = np.array([(end_x - xm) ** 2, end_x - xm, 1.0])
        se_pred = math.sqrt(s2 + float(J @ cov @ J))
        buffer = self.z * se_pred
        fc.projected_util_at_cycle_end = u_end
        fc.safety_buffer_pct = buffer
        fc.capacity_to_add_pct = max(0.0, (u_end + buffer) / self.threshold - 1) * 100
        return fc

    def _fill_dates(self, fc: Forecast, coeffs, x: float, u_now: float) -> None:
        if u_now >= self.threshold:
            fc.threshold_date = fc.date
            fc.days_until_threshold = 0
        else:
            t = _first_crossing(coeffs, self.threshold, x, x + self.horizon_days)
            if t is None:
                return
            fc.days_until_threshold = int(math.ceil(t - x))
            fc.threshold_date = fc.date + timedelta(days=fc.days_until_threshold)
        fc.procurement_deadline = fc.threshold_date - timedelta(days=self.lead_days)
        fc.days_until_procurement = fc.days_until_threshold - self.lead_days
        fc.overdue = fc.days_until_procurement < 0

    def _status(self, fc: Forecast) -> str:
        if self._y[-1] >= self.threshold:
            return "breached"
        if fc.days_until_procurement is None:
            return "ok"
        if fc.overdue:
            return "overdue"
        if fc.days_until_procurement <= 7:
            return "order now"
        if fc.days_until_procurement <= self.plan_window_days:
            return "plan"
        return "ok"


# ---------------------------------------------------------------- helpers

def _as_date(d) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if hasattr(d, "date"):  # pandas Timestamp
        return d.date()
    return date.fromisoformat(str(d)[:10])


def _uncentre(cc, xm: float) -> np.ndarray:
    """Coefficients of p(x - xm) expressed in powers of x."""
    a, b, c = cc
    return np.array([a, b - 2 * a * xm, a * xm * xm - b * xm + c])


def _confidence(history_days: float, days_ahead: int | None, rmse: float) -> str:
    """How far we're extrapolating relative to how much history we have.

    A quadratic fitted on 30 days says little about day 800. Confidence is high
    only when the forecast horizon is no longer than the history behind it.
    """
    if history_days < 90:
        return "low"
    if days_ahead is None:
        level = 2 if history_days >= 180 else 1
    else:
        ratio = days_ahead / history_days
        level = 2 if ratio <= 1.0 else 1 if ratio <= 2.0 else 0
    if rmse > 5:
        level -= 1
    return ("low", "medium", "high")[max(level, 0)]


def _first_crossing(coeffs, threshold: float, x0: float, x1: float) -> float | None:
    """First x in (x0, x1] where the polynomial rises through ``threshold``."""
    p = np.poly1d(coeffs) - threshold
    f0 = p(x0)
    if f0 >= 0:
        return x0
    roots = [r.real for r in np.atleast_1d(p.roots) if abs(r.imag) < 1e-9 and x0 < r.real <= x1]
    for r in sorted(roots):
        lo, hi = max(x0, r - 1), min(x1, r + 1)
        if p(lo) < 0 <= p(hi):
            return float(brentq(p, lo, hi))
    return None
