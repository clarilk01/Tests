"""Gel Performance Tool - dashboard.

Run from the repository folder:   streamlit run app.py
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from gel_tool import assess, load_runs, score_runs, simulate_runs  # noqa: E402
from gel_tool.config import KPIS, REPLACE_FROM, WATCH_FROM  # noqa: E402
from gel_tool.score import explain  # noqa: E402

LINE = "#2a78d6"
MUTED = "#8a8984"
# Reserved status colors; always shown together with an icon and a label.
STATUS = {
    "Good": ("#0aac23", "✅"),
    "Watch": ("#fbb315", "⚠️"),
    "Replace gel": ("#dc3c3d", "⛔"),
}

st.set_page_config(page_title="Gel Performance Tool", page_icon="🧪", layout="wide")

# ---------------------------------------------------------------- data
st.sidebar.title("🧪 Gel Performance Tool")
source = st.sidebar.radio("Data", ["Example column", "Upload my CSV"])
if source == "Upload my CSV":
    upload = st.sidebar.file_uploader(
        "CSV with: run, date, pressure_bar, plates_per_m, asymmetry, yield_pct", type="csv")
    if upload is None:
        st.info("Upload a CSV in the sidebar, or switch back to the example column.")
        st.stop()
    try:
        runs = load_runs(upload)
    except ValueError as err:
        st.error(str(err))
        st.stop()
else:
    n_runs = st.sidebar.slider("Number of example runs", 20, 150, 100, 10)
    runs = simulate_runs(n_runs)

scored = score_runs(runs)
first, last = int(scored["run"].min()), int(scored["run"].max())
run = st.sidebar.slider("Run to look at", first, last, last)
result = assess(scored, run)
row = scored[scored["run"] == run].iloc[0]
color, icon = STATUS[result["status"]]

# ---------------------------------------------------------------- headline
st.title("Gel Performance Tool")
st.caption("One replacement score from 0 to 1 for the chromatography gel, built from 4 KPIs measured "
           "after every run. 0 = like a freshly packed gel, 1 = worn out, replace the gel.")

c1, c2, c3 = st.columns(3)
c1.metric(f"Replacement score · run {run}", f"{result['score']:.2f}")
c2.metric("Status", f"{icon} {result['status']}")
runs_left = result["runs_left"]
if runs_left is None or runs_left > 100:
    left_text = "100+ runs"
elif runs_left == 0:
    left_text = "Now"
else:
    left_text = f"~{runs_left} runs"
c3.metric("Replacement expected in", left_text,
          help=f"Straight line through the last 10 scores, extended until it reaches {REPLACE_FROM}.")

box = {"Good": st.success, "Watch": st.warning, "Replace gel": st.error}[result["status"]]
box(f"**{result['action']}**: {result['reason']}", icon=icon)

# ---------------------------------------------------------------- score trend
fig = go.Figure()
top = 1
for name, lo, hi in [("Good", 0, WATCH_FROM), ("Watch", WATCH_FROM, REPLACE_FROM), ("Replace gel", REPLACE_FROM, top)]:
    zone_color = STATUS[name][0]
    fig.add_hrect(y0=lo, y1=hi, fillcolor=zone_color, opacity=0.10, line_width=0, layer="below",
                  annotation_text=f"{STATUS[name][1]} {name}", annotation_position="top right",
                  annotation_font_size=12)
fig.add_trace(go.Scatter(x=scored["run"], y=scored["score"], mode="lines", name="Score",
                         line=dict(color=LINE, width=2),
                         hovertemplate="Run %{x}: score %{y:.2f}<extra></extra>"))
fig.add_trace(go.Scatter(x=[run], y=[result["score"]], mode="markers", name=f"Run {run}",
                         marker=dict(size=12, color=LINE, line=dict(width=2, color="white")),
                         hovertemplate="Run %{x}: score %{y:.2f}<extra></extra>"))
fig.update_layout(title=dict(text="Replacement score per run", x=0, font=dict(size=15)),
                  height=360, margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
                  xaxis_title="Column run", yaxis_title="Score (0–1)", hovermode="x")
fig.update_yaxes(range=[0, 1])
fig.update_xaxes(showgrid=False)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- explanation
st.subheader(f"How the score of run {run} is calculated")
st.markdown(
    "Each KPI gets its own score: **0** at the *new column* value, **1** at the *limit*, "
    "on a straight line in between. The overall score is the weighted sum of those points.")
table = explain(row)
st.dataframe(table, hide_index=True, width="stretch", column_config={
    "KPI score": st.column_config.NumberColumn(format="%.3f"),
    "Points": st.column_config.NumberColumn(format="%.3f"),
})
st.markdown(f"**Total = {' + '.join(f'{p:.3f}' for p in table['Points'])} = {result['score']:.3f}**  ·  "
            f"most worn KPI: **{KPIS[result['worst_kpi']]['label']}**")

# ---------------------------------------------------------------- KPI trends
st.subheader("The 4 KPIs over time")
cols = st.columns(2)
for i, (kpi, cfg) in enumerate(KPIS.items()):
    fig = go.Figure(go.Scatter(x=scored["run"], y=scored[kpi], mode="lines", name=cfg["label"],
                               line=dict(color=LINE, width=2),
                               hovertemplate=f"Run %{{x}}: %{{y}} {cfg['unit']}<extra></extra>"))
    fig.add_hline(y=cfg["new"], line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text=f"New {cfg['new']}", annotation_position="top right")
    for limit in [cfg["limit"], cfg.get("limit_low")]:
        if limit is not None:
            fig.add_hline(y=limit, line=dict(color=STATUS["Replace gel"][0], width=1, dash="dash"),
                          annotation_text=f"⛔ Limit {limit}", annotation_position="bottom left")
    fig.add_vline(x=run, line=dict(color=MUTED, width=1))
    values = list(scored[kpi]) + [cfg["new"], cfg["limit"], cfg.get("limit_low", cfg["new"])]
    pad = 0.08 * (max(values) - min(values))
    fig.update_yaxes(range=[min(values) - pad, max(values) + pad])
    fig.update_layout(title=dict(text=f"{cfg['label']} ({cfg['unit']})", x=0, font=dict(size=14)),
                      height=280, margin=dict(l=10, r=10, t=45, b=10), showlegend=False,
                      xaxis_title="Column run", hovermode="x")
    fig.update_xaxes(showgrid=False)
    with cols[i % 2]:
        st.plotly_chart(fig, width="stretch")
        st.caption(cfg["meaning"])

with st.expander("All data"):
    st.dataframe(scored, hide_index=True, width="stretch")
    st.download_button("Download as CSV", scored.to_csv(index=False), "gel_performance.csv", "text/csv")
