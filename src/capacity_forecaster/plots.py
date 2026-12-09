"""Charts: a forecast dashboard and backtest summaries (Matplotlib), plus an
optional interactive Plotly version of the dashboard."""

from __future__ import annotations

from datetime import timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .forecaster import CapacityForecaster, Forecast  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
DATA = "#3e7cb1"
FIT = "#d9822b"
LIMIT = "#c23030"
OK = "#2d8a4e"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11,
})


def _curve(fc: CapacityForecaster, last: Forecast, ahead: int):
    days = np.arange(0, ahead + 1)
    dates = [last.date + timedelta(days=int(d)) for d in days]
    return dates, fc.predict(days)


def dashboard(fc: CapacityForecaster, df: pd.DataFrame, title: str, path: str,
              truth_day: int | None = None) -> None:
    """Readings, fitted trend, threshold, crossing and order deadline."""
    last = fc.history[-1]
    ahead = max((last.days_until_threshold or 0) + 120, fc.cycle_days)
    f_dates, f_vals = _curve(fc, last, ahead)

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.plot(df["date"], df["utilization"], color=DATA, lw=0.8, alpha=0.75, label="Daily utilization")
    ax.plot(f_dates, np.clip(f_vals, 0, 120), color=FIT, lw=2, label="Forecast trend")
    if last.rmse:
        ax.fill_between(f_dates, f_vals - 1.645 * last.rmse, f_vals + 1.645 * last.rmse,
                        color=FIT, alpha=0.12, lw=0, label="Daily range (90%)")
    ax.axhline(fc.threshold, color=LIMIT, ls="--", lw=1.2)
    ax.text(df["date"].iloc[0], fc.threshold - 5, f"Threshold {fc.threshold:.0f}%", color=LIMIT, fontsize=9)

    if last.procurement_deadline:
        ax.axvline(last.procurement_deadline, color=INK, lw=1.2)
        ax.text(last.procurement_deadline, 8, f" Order by\n {last.procurement_deadline:%b %d, %Y}",
                color=INK, fontsize=9, va="bottom")
    if last.threshold_date:
        ax.axvline(last.threshold_date, color=LIMIT, lw=1.2)
        ax.text(last.threshold_date, 8, f" Full on\n {last.threshold_date:%b %d, %Y}",
                color=LIMIT, fontsize=9, va="bottom")
    if truth_day is not None:
        td = df["date"].iloc[0] + pd.Timedelta(days=truth_day)
        ax.axvline(td, color=OK, lw=1, ls=":")
        ax.text(td, 96, " true crossing", color=OK, fontsize=8)

    ax.set_ylim(0, 105)
    ax.set_ylabel("Utilization (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    sub = (f"{last.n_readings} days of data | confidence: {last.confidence} | status: {last.status}"
           + (f" | buy +{last.capacity_to_add_pct:.0f}% capacity (incl. {last.safety_buffer_pct:.1f} pt buffer)"
              if last.capacity_to_add_pct is not None else ""))
    ax.set_title(f"{title}\n", loc="left")
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def convergence(traj: pd.DataFrame, truth_day: int, lead_days: int, order_day: int | None,
                title: str, path: str) -> None:
    """Predicted vs true days to threshold as data accumulates."""
    t = traj[(traj["day"] <= truth_day) & (traj["day"] >= 30)]
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    ax.plot(t["day"], t["true_days_to_threshold"], color=OK, lw=2, label="True days left")
    for conf, alpha in (("low", 0.25), ("medium", 0.6), ("high", 1.0)):
        m = t["confidence"] == conf
        ax.scatter(t.loc[m, "day"], t.loc[m, "predicted_days_to_threshold"], s=4, color=FIT,
                   alpha=alpha, label=f"Predicted ({conf} confidence)")
    pred = t.dropna(subset=["predicted_days_to_threshold"])
    if len(pred) and pred["day"].iloc[0] > 60:
        ax.axvspan(30, pred["day"].iloc[0], color=MUTED, alpha=0.08, lw=0)
        ax.text((30 + pred["day"].iloc[0]) / 2, 120, "no crossing\nforecast yet",
                ha="center", fontsize=8, color=MUTED)
    ax.axhline(lead_days, color=INK, ls="--", lw=1)
    ax.text(5, lead_days + 15, f"Lead time {lead_days} days", fontsize=9, color=INK)
    top = min(1600, max(t["true_days_to_threshold"].max(), t["predicted_days_to_threshold"].max()) * 1.1)
    ax.set_ylim(0, top)
    ax.set_xlim(0, truth_day + 10)
    if order_day is not None:
        ax.axvline(order_day, color=INK, lw=1.2)
        ax.text(order_day, top * 0.9, f" Order placed (day {order_day})", fontsize=9)
    ax.set_xlabel("Days of history")
    ax.set_ylabel("Days until threshold")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def margins(mc: pd.DataFrame, path: str) -> None:
    """Median slack (days) before the true crossing, by scenario and policy."""
    policies = ["forecaster", "linear_90d", "static_70"]
    labels = {"forecaster": "This forecaster", "linear_90d": "Linear trend (90 days)",
              "static_70": "Order at 70%"}
    colors = {"forecaster": FIT, "linear_90d": DATA, "static_70": MUTED}
    scen = list(dict.fromkeys(mc["scenario"]))
    x = np.arange(len(scen))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    for i, p in enumerate(policies):
        sub = mc[mc["policy"] == p].set_index("scenario").loc[scen]
        bars = ax.bar(x + (i - 1) * w, sub["median_margin_days"], w, color=colors[p], label=labels[p])
        for b, rate in zip(bars, sub["on_time_rate"], strict=True):
            y = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, y + (4 if y >= 0 else -14), f"{rate:.0%}",
                    ha="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, scen)
    ax.set_ylabel("Median days of slack\n(negative = hardware arrives late)")
    ax.set_title("Did the hardware arrive before capacity ran out? (labels: on-time rate)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def interactive_dashboard(fc: CapacityForecaster, df: pd.DataFrame, title: str, path: str) -> None:
    """Plotly HTML version of :func:`dashboard` (needs ``pip install plotly``)."""
    import plotly.graph_objects as go

    last = fc.history[-1]
    ahead = max((last.days_until_threshold or 0) + 120, fc.cycle_days)
    f_dates, f_vals = _curve(fc, last, ahead)
    fig = go.Figure()
    fig.add_scatter(x=df["date"], y=df["utilization"], mode="lines", name="Daily utilization",
                    line=dict(color=DATA, width=1))
    fig.add_scatter(x=f_dates, y=f_vals, mode="lines", name="Forecast trend", line=dict(color=FIT, width=3))
    fig.add_hline(y=fc.threshold, line=dict(color=LIMIT, dash="dash"),
                  annotation_text=f"Threshold {fc.threshold:.0f}%")
    for d, label, color in ((last.procurement_deadline, "Order by", INK), (last.threshold_date, "Full on", LIMIT)):
        if d:
            fig.add_vline(x=pd.Timestamp(d).value / 1e6, line=dict(color=color),
                          annotation_text=f"{label} {d:%b %d, %Y}")
    fig.update_layout(title=title, yaxis_title="Utilization (%)", template="simple_white",
                      yaxis_range=[0, 105], hovermode="x unified")
    fig.write_html(path, include_plotlyjs="cdn")
