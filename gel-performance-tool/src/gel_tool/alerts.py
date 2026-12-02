"""Decide what the score means: status, recommended action and forecast."""

import numpy as np

from .config import KPIS, REPLACE_FROM, TREND_RUNS, WATCH_FROM

# What to do in the Watch zone, depending on the most worn KPI, and why.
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
                  "A cleaning-in-place cycle restores it."),
}


def status_of(score):
    """Good / Watch / Replace gel, from the overall score (higher = more worn)."""
    if score < WATCH_FROM:
        return "Good"
    if score < REPLACE_FROM:
        return "Watch"
    return "Replace gel"


def recommend(scored_row):
    """Return (most worn KPI, action, reason).

    Good  -> no action.
    Watch -> try to recover the gel; the most worn KPI decides how.
    Replace gel -> replace it.
    """
    worst = max(KPIS, key=lambda k: scored_row[f"{k}_score"])
    label = KPIS[worst]["label"].lower()
    status = status_of(scored_row["score"])
    if status == "Good":
        return worst, "No action needed", f"All KPIs are healthy. Keep an eye on {label}, the most worn one."
    if status == "Watch":
        action, reason = ACTIONS[worst]
        return worst, action, reason
    return worst, "Replace the gel", (
        f"The score is {scored_row['score']:.2f}, above the replacement limit of {REPLACE_FROM}. "
        f"The gel is worn out; {label} is the most worn KPI.")


def runs_until_replacement(scored, upto_run=None):
    """Estimate how many more runs before the score reaches the replacement limit.

    Draws a straight line through the last TREND_RUNS scores. Returns None when
    the score is not going up (no end in sight) and 0 when it is already there.
    """
    data = scored if upto_run is None else scored[scored["run"] <= upto_run]
    recent = data.tail(TREND_RUNS)
    if len(recent) < 3:
        return None
    slope, intercept = np.polyfit(recent["run"], recent["score"], 1)
    current = recent["score"].iloc[-1]
    if current >= REPLACE_FROM:
        return 0
    if slope < 1e-9:  # flat or falling (tiny tolerance for rounding errors)
        return None
    last_run = recent["run"].iloc[-1]
    crossing_run = (REPLACE_FROM - intercept) / slope
    return max(0, int(np.floor(round(crossing_run - last_run, 6))))


def assess(scored, run=None):
    """Everything about one run (latest by default) in a dictionary."""
    row = scored.iloc[-1] if run is None else scored[scored["run"] == run].iloc[0]
    worst, action, reason = recommend(row)
    return {
        "run": int(row["run"]),
        "score": float(row["score"]),
        "status": status_of(row["score"]),
        "worst_kpi": worst,
        "action": action,
        "reason": reason,
        "runs_left": runs_until_replacement(scored, int(row["run"])),
    }
