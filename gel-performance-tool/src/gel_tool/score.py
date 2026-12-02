"""Turn the 4 KPI measurements into one 0-1 performance score.

Step 1 - KPI score: each KPI becomes 0-1 on a straight line,
         1 at the 'new column' value and 0 at the action limit.
Step 2 - Overall score: weighted average of the 4 KPI scores.
"""

import numpy as np
import pandas as pd

from .config import KPIS


def kpi_score(kpi, value):
    """0-1 score for one KPI value (works on single numbers and on columns)."""
    cfg = KPIS[kpi]
    value = np.asarray(value, dtype=float)
    if kpi == "asymmetry":
        # Best at 1.0; use the upper limit above 1.0 and the lower limit below it.
        limit = np.where(value >= cfg["new"], cfg["limit"], cfg["limit_low"])
    else:
        limit = cfg["limit"]
    score = (value - limit) / (cfg["new"] - limit)
    return np.clip(score, 0, 1)


def score_runs(runs):
    """Add a '<kpi>_score' column per KPI and the overall 'score' column."""
    out = runs.copy()
    out["score"] = 0.0
    for kpi, cfg in KPIS.items():
        out[f"{kpi}_score"] = kpi_score(kpi, out[kpi])
        out["score"] += cfg["weight"] * out[f"{kpi}_score"]
    out["score"] = out["score"].round(3)
    return out


def explain(row):
    """Table showing how the overall score of one run was built, KPI by KPI."""
    lines = []
    for kpi, cfg in KPIS.items():
        s = float(kpi_score(kpi, row[kpi]))
        lines.append({
            "KPI": cfg["label"],
            "Measured": row[kpi],
            "New column": str(cfg["new"]),
            "Action limit": f"{cfg['limit_low']} or {cfg['limit']}" if "limit_low" in cfg else str(cfg["limit"]),
            "KPI score": round(s, 3),
            "Weight": f"{cfg['weight']:.0%}",
            "Points": round(cfg["weight"] * s, 3),
        })
    return pd.DataFrame(lines)
