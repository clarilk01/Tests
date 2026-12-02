"""Get the column run data: simulate it, or load your own CSV.

One row = one column run, with the 4 KPIs measured after it.
"""

import numpy as np
import pandas as pd

from .config import KPIS

COLUMNS = ["run", "date"] + list(KPIS)


def simulate_runs(n_runs=100, seed=1):
    """Make example data for a column that slowly wears out.

    Each KPI moves from its 'new' value towards its limit, a bit faster near
    the end of the column's life (wear speeds up), plus random measurement noise.
    """
    rng = np.random.default_rng(seed)
    run = np.arange(1, n_runs + 1)
    life = run / n_runs  # 0 = new column, 1 = end of this data set

    # Pressure creeps up steadily; the bed structure (plates, asymmetry) holds
    # longer but then fails faster, so it becomes the most worn KPI late in life.
    data = pd.DataFrame({
        "run": run,
        "date": pd.date_range("2025-01-06", periods=n_runs, freq="D").date,
        "pressure_bar": 1.5 + 1.3 * life + rng.normal(0, 0.05, n_runs),
        "plates_per_m": 3000 - 1550 * life ** 2.2 + rng.normal(0, 60, n_runs),
        "asymmetry": 1.02 + 0.75 * life ** 2.2 + rng.normal(0, 0.03, n_runs),
        "yield_pct": 95 - 10 * life ** 1.5 + rng.normal(0, 0.6, n_runs),
    })
    return data.round({"pressure_bar": 2, "plates_per_m": 0, "asymmetry": 2, "yield_pct": 1})


def load_runs(path_or_file):
    """Read run data from a CSV with the columns: run, date, pressure_bar,
    plates_per_m, asymmetry, yield_pct. Raises a clear error if one is missing."""
    data = pd.read_csv(path_or_file)
    missing = [c for c in COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(missing)}")
    return data[COLUMNS].sort_values("run").reset_index(drop=True)
