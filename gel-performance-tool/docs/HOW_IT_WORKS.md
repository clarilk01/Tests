# How the Gel Performance Tool works

This document explains, in plain language, what the tool does, how the score
is calculated, and what each file (module) is responsible for.

---

## 1. The idea in one paragraph

A chromatography column slowly wears out: the gel bed compacts, gets dirty and
develops gaps. After every run we measure **4 KPIs** that show this wear. The
tool turns those 4 numbers into **one score from 0 to 1**. A freshly packed
column scores 1, and 0 means the column has reached its action limits. From
the score it gives a **status** (Good / Watch / Action needed). It also
**recommends what to do** (fluidize, repack or clean) and **estimates how many
runs are left** before action is needed.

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

| KPI | Unit | New column | Action limit | Weight | What it tells you |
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

Each KPI is placed on a straight line between its *new column* value (score 1)
and its *action limit* (score 0):

```
KPI score = (measured − limit) / (new − limit)
```

The result is kept between 0 and 1. So a value halfway between new and the
limit gives 0.5. A value worse than the limit gives 0, and a value better than
new gives 1. You can read a KPI score as "how much of the healthy range is
still left": 0.66 means 66 % of the way from the limit back to new.

The formula works for KPIs that should be low (pressure) and KPIs that should
be high (plates, yield), because the sign of `(new − limit)` takes care of it.
**Peak asymmetry** is the special case. It is best at 1.0 and bad in both
directions, so it uses the limit 1.8 when it is above 1.0 and 0.8 when it is
below.

### Step 2: the overall score

The overall score is the **weighted sum** of the 4 KPI scores:

```
Score = 0.30 × pressure score + 0.30 × plate score + 0.20 × asymmetry score + 0.20 × yield score
```

### Worked example: run 60 of the example column

| KPI | Measured | New | Limit | KPI score | Weight | Points |
|---|---|---|---|---|---|---|
| Back pressure | 2.26 bar | 1.5 | 3.0 | (2.26 − 3.0) / (1.5 − 3.0) = **0.493** | 30 % | 0.148 |
| Plate count | 2496 /m | 3000 | 1500 | (2496 − 1500) / (3000 − 1500) = **0.664** | 30 % | 0.199 |
| Peak asymmetry | 1.26 | 1.0 | 1.8 | (1.26 − 1.8) / (1.0 − 1.8) = **0.675** | 20 % | 0.135 |
| Product yield | 90.1 % | 95 | 80 | (90.1 − 80) / (95 − 80) = **0.673** | 20 % | 0.135 |
| **Total** | | | | | | **0.617** |

The dashboard shows this same table for whichever run you select.

---

## 4. From score to decision

### Status

| Score | Status | Meaning |
|---|---|---|
| 0.7 – 1 | ✅ **Good** | Column performs as expected. |
| 0.4 – 0.7 | ⚠️ **Watch** | Wear is visible; plan maintenance. |
| 0 – 0.4 | ⛔ **Action needed** | Act before the next runs. |

Run 60 scores 0.617 (shown as 0.62), so its status is **Watch**.

### Recommended action

The **weakest KPI** (the lowest KPI score) decides the action, because it
points to the cause of the wear:

| Weakest KPI | Action | Why |
|---|---|---|
| Back pressure | **Fluidize the bed** | High pressure means the bed has compacted or is fouled. Fluidizing (and cleaning) loosens and resettles it. |
| Plate count | **Repack the column** | Voids or channels in the bed; only repacking fixes the bed structure. |
| Peak asymmetry | **Repack the column** | Tailing or fronting means an uneven bed; repacking gives a homogeneous bed. |
| Product yield | **Clean the resin (CIP)** | The resin is losing binding capacity, usually from fouling. Replace the resin if cleaning doesn't help. |

When the status is Good, the tool says **"No action needed"** and names the
weakest KPI to keep an eye on.

In run 60, back pressure is the weakest (0.493), so the advice is
**Fluidize the bed**.

### Forecast: runs until action

The tool draws a **straight line through the last 10 scores** and extends it
until it reaches 0.4, the start of "Action needed". In the example, scores
over runs 51–60 drop by about **0.0095 per run**. From 0.617 that reaches
0.4 in about **22 runs**.

- If the score is not going down, there is no forecast ("100+ runs").
- If the score is already below 0.4, it says "Now".

---

## 5. What each module does

All code is in `src/gel_tool/`. Each file has one job.

| File | Job | Main functions |
|---|---|---|
| `config.py` | **All the numbers in one place**: for each KPI the new-column value, action limit, weight and description, plus the status thresholds (0.7 / 0.4) and how many runs the forecast uses (10). Change limits here, nowhere else. | `KPIS`, `GOOD_FROM`, `WATCH_FROM`, `TREND_RUNS` |
| `data.py` | **Gets the data.** `simulate_runs()` makes an example column that wears out over 100 runs: pressure creeps up first, the bed structure fails later. `load_runs()` reads your own CSV and tells you if a column is missing. | `simulate_runs`, `load_runs` |
| `score.py` | **Calculates the score** (section 3). `kpi_score()` does step 1 for one KPI, and `score_runs()` adds all KPI scores and the overall score to the data. `explain()` builds the "how was this calculated" table. | `kpi_score`, `score_runs`, `explain` |
| `alerts.py` | **Turns the score into a decision** (section 4): status, recommended action from the weakest KPI, and the runs-left forecast. `assess()` returns all of it for one run. | `status_of`, `recommend`, `runs_until_action`, `assess` |
| `__init__.py` | Makes the folder a package so you can write `from gel_tool import score_runs`. | — |

Outside the package:

| File | Job |
|---|---|
| `app.py` | The **Streamlit dashboard**: score, status, action and forecast at the top; the score trend with Good / Watch / Action zones; the calculation table; the 4 KPI trends with their limits; and the data download. It only displays. All logic lives in the modules above. |
| `tests/test_gel_tool.py` | 16 automatic checks that the maths does what this document says (e.g. "halfway between new and limit = 0.5", "the weakest KPI picks the action"). |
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
  the limit as equally bad, which makes it easy to explain and check by hand.
- **Weights are a judgement call** (30/30/20/20). They should be agreed with
  the process experts for your column.
- **The forecast** assumes the recent trend continues. It is a planning aid,
  not a guarantee, and it reacts to noise when the trend is flat.
- **The example data is simulated.** The scores mean something only once real
  measurements and real limits are used.
