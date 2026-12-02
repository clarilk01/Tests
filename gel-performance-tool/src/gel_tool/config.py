"""All the numbers the tool uses, in one place.

Change these to match your own column and resin. Nothing else in the tool
has hard-coded limits.
"""

# The 4 KPIs measured after each column run.
#   new    = value of a freshly packed, healthy column  -> KPI score 0
#   limit  = value at which the gel is worn out          -> KPI score 1
#   weight = how much the KPI counts in the overall score (weights add up to 1)
KPIS = {
    "pressure_bar": {
        "label": "Back pressure",
        "unit": "bar",
        "new": 1.5,
        "limit": 3.0,
        "weight": 0.30,
        "meaning": "Rises when the gel bed compacts or gets fouled.",
    },
    "plates_per_m": {
        "label": "Plate count",
        "unit": "plates/m",
        "new": 3000,
        "limit": 1500,
        "weight": 0.30,
        "meaning": "Column efficiency from a pulse test; drops when the bed gets voids or channels.",
    },
    "asymmetry": {
        "label": "Peak asymmetry",
        "unit": "As",
        # Asymmetry is best at 1.0 and bad in BOTH directions:
        # tailing (above 1.0) up to 1.8, fronting (below 1.0) down to 0.8.
        "new": 1.0,
        "limit": 1.8,
        "limit_low": 0.8,
        "weight": 0.20,
        "meaning": "Shape of the test peak; 1.0 is a perfect peak, tailing or fronting means a damaged bed.",
    },
    "yield_pct": {
        "label": "Product yield",
        "unit": "%",
        "new": 95.0,
        "limit": 80.0,
        "weight": 0.20,
        "meaning": "Share of product recovered; falls when the resin loses binding capacity.",
    },
}

# Overall score -> status   (0 = new gel, 1 = gel must be replaced)
WATCH_FROM = 0.5    # score < 0.5          -> Good
REPLACE_FROM = 0.7  # 0.5 <= score < 0.7   -> Watch
                    # score >= 0.7         -> Replace gel

# Forecast: how many recent runs to fit the trend line through.
TREND_RUNS = 10
