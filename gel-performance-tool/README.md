# Gel Performance Monitoring Tool

> **Portfolio project built on synthetic data only.** No real process data or limits are used;
> all numbers are invented to demonstrate the method.

A simple monitoring tool for chromatography column performance. It helps
operators decide when to fluidize, repack or clean a column.

## Business problem
Chromatography columns gradually degrade during operation, leading to:
- Reduced separation efficiency
- Increased back pressure
- Product loss
- Unplanned downtime

## What the tool does
1. Takes **4 KPIs** measured after each column run: back pressure, plate
   count, peak asymmetry and product yield.
2. Turns them into **one performance score from 0 to 1**: 1 = freshly
   packed column, 0 = at the action limits.
3. Gives a **status**: ✅ Good (0.7–1), ⚠️ Watch (0.4–0.7), ⛔ Action needed (0–0.4).
4. **Recommends an action** based on the weakest KPI: fluidize the bed,
   repack the column or clean the resin.
5. **Forecasts** how many runs are left before action is needed.
6. Shows it all in an **interactive dashboard**.

📖 **[How it works](docs/HOW_IT_WORKS.md)** explains the score with a worked
example, the decision rules, and what each module does.

## Project structure
```
app.py                 dashboard (Streamlit)
src/gel_tool/
    config.py          KPI limits, weights and thresholds (change them here)
    data.py            example data / load your own CSV
    score.py           KPI scores and the overall 0-1 score
    alerts.py          status, recommended action, runs-left forecast
tests/                 automatic checks of the calculations
docs/HOW_IT_WORKS.md   explanation of the method and the modules
```

## Run it
Open a terminal, go into this folder, then install and start:
```
cd Tests/gel-performance-tool
pip install -r requirements.txt
streamlit run app.py
```
Optional: `pytest` runs the checks.

## Technologies
Python (pandas, NumPy), Plotly, Streamlit, pytest.
