# How the Gel Performance Tool works

This document explains, in plain language, what the tool does, how the score
is calculated, and what each file (module) is responsible for.

---

## 1. The idea in one paragraph

A chromatography column slowly wears out: the gel bed compacts, gets dirty and
develops gaps. After every run we measure **4 KPIs** that show this wear. The
tool turns those 4 numbers into **one replacement score from 0 to 1**. A
freshly packed gel scores 0, and the closer the score gets to 1, the more worn
the gel is: **a score close to 1 means the gel should be replaced**. From the
score it gives a **status** (Good / Watch / Replace gel). In the Watch zone it
**recommends how to recover the gel** (fluidize, repack or clean), and it
**estimates how many runs are left** before the gel must be replaced.

```
 measurements          step 1              step 2             step 3
┌──────────────┐   ┌───────────────┐   ┌──────────────┐   ┌──────────────────────┐
│ 4 KPIs per   │──▶│ score each KPI│──▶│ weighted     │──▶│ status + action +    │
│ column run   │   │ 0–1           │   │ overall score│   │ runs left (forecast) │
└──────────────┘   └───────────────┘   └──────────────┘   └──────────────────────┘
   data.py            score.py            score.py             alerts.py
                    (limits in config.py)
```

---

## 2. The 4 KPIs

| KPI | Unit | New column (score 0) | Limit (score 1) | Weight | What it tells you |
|---|---|---|---|---|---|
| Back pressure | bar | 1.5 | 3.0 | 30 % | Goes **up** when the bed compacts or gets fouled. |
| Plate count | plates/m | 3000 | 1500 | 30 % | Column efficiency from a pulse test. Goes **down** when the bed has voids or channels. |
| Peak asymmetry | As | 1.0 | 0.8 or 1.8 | 20 % | Shape of the test peak. 1.0 is perfect. Above 1.0 is tailing, below is fronting; both mean an uneven bed. |
| Product yield | % | 95 | 80 | 20 % | Share of product recovered. Goes **down** when the resin loses binding capacity. |

Pressure and plate count weigh more (30 % each) because they are the most
direct signs of the bed's physical condition. All these numbers live in
`config.py` and can be changed to match your own column.

---

## 3. How the score is calculated

### Step 1: a score per KPI (0 to 1)

Each KPI is placed on a straight line between its *new column* value (score 0)
and its *limit* (score 1):

```
KPI score = (measured − new) / (limit − new)
```

The result is kept between 0 and 1. So a value halfway between new and the
limit gives 0.5. A value better than new gives 0, and a value past the limit
gives 1. You can read a KPI score as "how much of the healthy range is used
up": 0.68 means the KPI has gone 68 % of the way from new to its limit.

The formula works for KPIs that rise with wear (pressure) and KPIs that fall
with wear (plates, yield), because the sign of `(limit − new)` takes care of it.
**Peak asymmetry** is the special case. It is best at 1.0 and bad in both
directions, so it uses the limit 1.8 when it is above 1.0 and 0.8 when it is
below.

### Step 2: the overall score

The overall score is the **weighted sum** of the 4 KPI scores:

```
Score = 0.30 × pressure score + 0.30 × plate score + 0.20 × asymmetry score + 0.20 × yield score
```

### Worked example: run 80 of the example column

| KPI | Measured | New | Limit | KPI score | Weight | Points |
|---|---|---|---|---|---|---|
| Back pressure | 2.52 bar | 1.5 | 3.0 | (2.52 − 1.5) / (3.0 − 1.5) = **0.680** | 30 % | 0.204 |
| Plate count | 2130 /m | 3000 | 1500 | (2130 − 3000) / (1500 − 3000) = **0.580** | 30 % | 0.174 |
| Peak asymmetry | 1.50 | 1.0 | 1.8 | (1.50 − 1.0) / (1.8 − 1.0) = **0.625** | 20 % | 0.125 |
| Product yield | 88.2 % | 95 | 80 | (88.2 − 95) / (80 − 95) = **0.453** | 20 % | 0.091 |
| **Total** | | | | | | **0.594** |

The dashboard shows this same table for whichever run you select.

---

## 4. From score to decision

### Status

| Score | Status | Meaning |
|---|---|---|
| 0 – 0.5 | ✅ **Good** | The gel performs as expected. |
| 0.5 – 0.7 | ⚠️ **Watch** | Wear is visible; try to recover the gel (see below). |
| 0.7 – 1 | ⛔ **Replace gel** | The gel is worn out and should be replaced. |

Run 80 scores 0.594 (shown as 0.59), so its status is **Watch**.

### Recommended action

- **Good:** "No action needed". The tool names the most worn KPI to keep an
  eye on.
- **Watch:** the **most worn KPI** (the highest KPI score) decides how to try
  to recover the gel, because it points to the cause of the wear:

| Most worn KPI | Action | Why |
|---|---|---|
| Back pressure | **Fluidize the bed** | High pressure means the bed has compacted or is fouled. Fluidizing (and cleaning) loosens and resettles it. |
| Plate count | **Repack the column** | Voids or channels in the bed; only repacking fixes the bed structure. |
| Peak asymmetry | **Repack the column** | Tailing or fronting means an uneven bed; repacking gives a homogeneous bed. |
| Product yield | **Clean the resin (CIP)** | The resin is losing binding capacity, usually from fouling. A cleaning-in-place cycle restores it. |

- **Replace gel:** **"Replace the gel"**. Recovery steps are no longer worth
  it at this level of wear.

In run 80, back pressure is the most worn KPI (0.680), so the advice is
**Fluidize the bed**.

### Forecast: runs until replacement

The tool draws a **straight line through the last 10 scores** and extends it
until it reaches 0.7, the replacement limit. In the example, scores over runs
71–80 rise by about **0.0105 per run**, so the line reaches 0.7 in about
**9 runs**.

- If the score is not going up, there is no forecast ("100+ runs").
- If the score is already 0.7 or more, it says "Now".

---

## 5. What each module does

All code is in `src/gel_tool/`. Each file has one job.

| File | Job | Main functions |
|---|---|---|
| `config.py` | **All the numbers in one place**: for each KPI the new-column value, action limit, weight and description, plus the status thresholds (0.5 / 0.7) and how many runs the forecast uses (10). Change limits here, nowhere else. | `KPIS`, `WATCH_FROM`, `REPLACE_FROM`, `TREND_RUNS` |
| `data.py` | **Gets the data.** `simulate_runs()` makes an example column that wears out over 100 runs: pressure creeps up first, the bed structure fails later. `load_runs()` reads your own CSV and tells you if a column is missing. | `simulate_runs`, `load_runs` |
| `score.py` | **Calculates the score** (section 3). `kpi_score()` does step 1 for one KPI, and `score_runs()` adds all KPI scores and the overall score to the data. `explain()` builds the "how was this calculated" table. | `kpi_score`, `score_runs`, `explain` |
| `alerts.py` | **Turns the score into a decision** (section 4): status, recommended action from the most worn KPI, and the runs-until-replacement forecast. `assess()` returns all of it for one run. | `status_of`, `recommend`, `runs_until_replacement`, `assess` |
| `__init__.py` | Makes the folder a package so you can write `from gel_tool import score_runs`. | — |

Outside the package:

| File | Job |
|---|---|
| `app.py` | The **Streamlit dashboard**: score, status, action and forecast at the top; the score trend with Good / Watch / Replace gel zones; the calculation table; the 4 KPI trends with their limits; and the data download. It only displays. All logic lives in the modules above. |
| `tests/test_gel_tool.py` | 19 automatic checks that the maths does what this document says (e.g. "halfway between new and limit = 0.5", "the most worn KPI picks the action", "0.7 or more means replace"). |
| `pytest.ini` | Test settings (also switches off a Dash plugin that crashes on Anaconda). |
| `requirements.txt` | The Python packages to install. |

How the modules connect:

```
config.py ──▶ score.py ──▶ alerts.py
                 ▲              │
data.py ─────────┘              ▼
                              app.py (dashboard)
```

---

## 6. Using your own data

Save a CSV with one row per column run and these columns:

| run | date | pressure_bar | plates_per_m | asymmetry | yield_pct |
|---|---|---|---|---|---|
| 1 | 2025-01-06 | 1.52 | 2980 | 1.03 | 94.8 |
| 2 | 2025-01-07 | 1.55 | 2955 | 1.04 | 94.6 |

Then choose **Upload my CSV** in the dashboard sidebar. If your column has
different healthy values or limits, change them in `config.py` first.

---

## 7. Limits of this approach (good to say when presenting)

- **Straight-line scoring** is a simplification. It treats every step towards
  the limit as equally much wear, which makes it easy to explain and check by hand.
- **Weights are a judgement call** (30/30/20/20). They should be agreed with
  the process experts for your column.
- **The forecast** assumes the recent trend continues. It is a planning aid,
  not a guarantee, and it reacts to noise when the trend is flat.
- **The example data is simulated.** The scores mean something only once real
  measurements and real limits are used.
