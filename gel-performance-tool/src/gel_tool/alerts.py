"""Decide what the score means: status, recommended action and forecast."""

import numpy as np

from .config import GOOD_FROM, KPIS, TREND_RUNS, WATCH_FROM

# What to do when a KPI is the weakest one, and why.
ACTIONS = {
    "pressure_bar": ("Fluidize the bed",
                     "High back pressure means the bed has compacted or is fouled. "
                     "Fluidizing (and cleaning) loosens and resettles it."),
    "plates_per_m": ("Repack the column",
                     "Low plate count means voids or channels in the bed. Only repacking fixes the bed structure."),
    "asymmetry": ("Repack the column",
                  "Tailing or fronting peaks mean the bed is uneven. Repacking gives a homogeneous bed."),
    "yield_pct": ("Clean the resin (CIP)",
                  "Falling yield means the resin is losing binding capacity, usually from fouling. "
                  "A cleaning-in-place cycle restores it; replace the resin if it doesn't."),
}


def status_of(score):
    """Good / Watch / Action needed, from the overall score."""
    if score >= GOOD_FROM:
        return "Good"
    if score >= WATCH_FROM:
        return "Watch"
    return "Action needed"


def recommend(scored_row):
    """Return (weakest KPI, action, reason). The weakest KPI decides the action."""
    weakest = min(KPIS, key=lambda k: scored_row[f"{k}_score"])
    action, reason = ACTIONS[weakest]
    if status_of(scored_row["score"]) == "Good":
        action = "No action needed"
        reason = f"All KPIs are healthy. Keep an eye on {KPIS[weakest]['label'].lower()}, the weakest one."
    return weakest, action, reason


def runs_until_action(scored, upto_run=None):
    """Estimate how many more runs before the score drops below the Watch limit.

    Draws a straight line through the last TREND_RUNS scores. Returns None when
    the score is not going down (no end in sight) and 0 when it is already below.
    """
    data = scored if upto_run is None else scored[scored["run"] <= upto_run]
    recent = data.tail(TREND_RUNS)
    if len(recent) < 3:
        return None
    slope, intercept = np.polyfit(recent["run"], recent["score"], 1)
    current = recent["score"].iloc[-1]
    if current < WATCH_FROM:
        return 0
    if slope > -1e-9:  # flat or rising (tiny tolerance for rounding errors)
        return None
    last_run = recent["run"].iloc[-1]
    crossing_run = (WATCH_FROM - intercept) / slope
    return max(0, int(np.floor(round(crossing_run - last_run, 6))))


def assess(scored, run=None):
    """Everything about one run (latest by default) in a dictionary."""
    row = scored.iloc[-1] if run is None else scored[scored["run"] == run].iloc[0]
    weakest, action, reason = recommend(row)
    return {
        "run": int(row["run"]),
        "score": float(row["score"]),
        "status": status_of(row["score"]),
        "weakest_kpi": weakest,
        "action": action,
        "reason": reason,
        "runs_left": runs_until_action(scored, int(row["run"])),
    }
