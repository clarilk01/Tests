"""All the numbers the tool uses, in one place.

Change these to match your own column and resin. Nothing else in the tool
has hard-coded limits.
"""

# The 4 KPIs measured after each column run.
#   new    = value of a freshly packed, healthy column  -> KPI score 1
#   limit  = value at which you must act                 -> KPI score 0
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

# Overall score -> status
GOOD_FROM = 0.7   # score >= 0.7         -> Good
WATCH_FROM = 0.4  # 0.4 <= score < 0.7  -> Watch
                  # score < 0.4          -> Action needed

# Forecast: how many recent runs to fit the trend line through.
TREND_RUNS = 10
