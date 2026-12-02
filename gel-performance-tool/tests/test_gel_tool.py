import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gel_tool import (  # noqa: E402
    assess, kpi_score, load_runs, recommend, runs_until_action, score_runs, simulate_runs, status_of,
)
from gel_tool.config import KPIS  # noqa: E402


def test_weights_add_up_to_one():
    assert sum(cfg["weight"] for cfg in KPIS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("kpi", list(KPIS))
def test_kpi_score_is_1_when_new_and_0_at_limit(kpi):
    assert kpi_score(kpi, KPIS[kpi]["new"]) == 1
    assert kpi_score(kpi, KPIS[kpi]["limit"]) == 0


def test_kpi_score_is_halfway_between_new_and_limit():
    assert kpi_score("pressure_bar", 2.25) == pytest.approx(0.5)   # halfway 1.5 -> 3.0
    assert kpi_score("plates_per_m", 2250) == pytest.approx(0.5)   # halfway 3000 -> 1500


def test_kpi_score_stays_between_0_and_1():
    assert kpi_score("pressure_bar", 9.0) == 0
    assert kpi_score("pressure_bar", 1.0) == 1


def test_asymmetry_is_bad_in_both_directions():
    assert kpi_score("asymmetry", 1.4) == pytest.approx(0.5)   # tailing, halfway to 1.8
    assert kpi_score("asymmetry", 0.9) == pytest.approx(0.5)   # fronting, halfway to 0.8
    assert kpi_score("asymmetry", 0.8) == 0


def test_overall_score_is_weighted_sum():
    runs = pd.DataFrame({"run": [1], "date": ["2025-01-01"], "pressure_bar": [2.25],
                         "plates_per_m": [3000], "asymmetry": [1.0], "yield_pct": [80.0]})
    # 0.3*0.5 + 0.3*1 + 0.2*1 + 0.2*0 = 0.65
    assert score_runs(runs)["score"].iloc[0] == pytest.approx(0.65)


def test_status_thresholds():
    assert status_of(0.7) == "Good"
    assert status_of(0.699) == "Watch"
    assert status_of(0.4) == "Watch"
    assert status_of(0.399) == "Action needed"


def test_weakest_kpi_decides_the_action():
    row = {"score": 0.3, "pressure_bar_score": 0.8, "plates_per_m_score": 0.1,
           "asymmetry_score": 0.5, "yield_pct_score": 0.6}
    weakest, action, _ = recommend(row)
    assert weakest == "plates_per_m" and action == "Repack the column"
    row["pressure_bar_score"] = 0.05
    assert recommend(row)[1] == "Fluidize the bed"


def test_good_column_needs_no_action():
    row = {"score": 0.9, "pressure_bar_score": 0.8, "plates_per_m_score": 0.95,
           "asymmetry_score": 0.9, "yield_pct_score": 0.99}
    assert recommend(row)[1] == "No action needed"


def test_forecast_on_a_straight_line():
    scored = pd.DataFrame({"run": range(1, 11), "score": [1 - 0.05 * i for i in range(10)]})
    # last score 0.55 at run 10, falling 0.05 per run -> reaches 0.4 at run 13
    assert runs_until_action(scored) == 3


def test_forecast_none_when_not_falling():
    scored = pd.DataFrame({"run": range(1, 11), "score": [0.8] * 10})
    assert runs_until_action(scored) is None


def test_example_column_wears_out():
    scored = score_runs(simulate_runs(100))
    assert assess(scored, 1)["status"] == "Good"
    assert assess(scored, 100)["status"] == "Action needed"


def test_load_runs_reports_missing_columns():
    csv = io.StringIO("run,date,pressure_bar\n1,2025-01-01,1.6\n")
    with pytest.raises(ValueError, match="plates_per_m"):
        load_runs(csv)
