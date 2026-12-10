"""
streamlit_app.py — Delivery Promise Optimization (Olist).

One scrolling page, three questions:
  1. What does lateness cost in satisfaction?
  2. Where does the promise break?
  3. What would a route-level promise policy buy?

Run locally:
    python src/build_dataset.py
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"

ACCENT = "#c2410c"   # late / cost
GOOD = "#0f766e"     # on time / benefit
NEUTRAL = "#94a3b8"
INK = "#18181b"
MUTED = "#71717a"
GRID = "#eceff1"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

BUCKET_LABELS = {
    "early 4+d": "Early 4+ days",
    "early 0-3d or on time": "Early 0–3 days / on time",
    "late 1-3d": "Late 1–3 days",
    "late 4-7d": "Late 4–7 days",
    "late 8d+": "Late 8+ days",
}

st.set_page_config(
    page_title="Delivery Promise Optimization — Olist",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
    <style>
      .block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }}
      #MainMenu, footer {{ visibility: hidden; }}
      header[data-testid="stHeader"] {{ background: transparent; }}
      html, body, [class*="st-"] {{ font-family: {FONT}; }}

      .eyebrow {{ font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; }}
      .hero h1 {{ font-size: 2.15rem; line-height: 1.15; margin: .25rem 0 .35rem 0; padding: 0; color: {INK}; }}
      .hero p {{ color: {MUTED}; font-size: 1.02rem; margin: 0 0 .2rem 0; max-width: 62ch; }}

      .sec {{ display: flex; align-items: center; gap: .65rem; margin: 2.2rem 0 .1rem 0; }}
      .sec h2 {{ font-size: 1.35rem; margin: 0; padding: 0; color: {INK}; }}
      .chip {{ background: {ACCENT}; color: white; font-weight: 600; font-size: .8rem;
               width: 1.55rem; height: 1.55rem; border-radius: 50%;
               display: inline-flex; align-items: center; justify-content: center; }}
      .blurb {{ color: {MUTED}; margin: 0 0 .9rem 2.2rem; max-width: 80ch; }}

      div[data-testid="stMetric"] {{ background: #fafafa; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
      div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .82rem; }}

      .note {{ border-left: 3px solid {NEUTRAL}; padding: .15rem 0 .15rem .8rem; color: {MUTED};
               font-size: .9rem; margin: .6rem 0 0 0; }}
      .note b {{ color: {INK}; }}
      hr {{ margin: 2rem 0 0 0 !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_orders() -> pd.DataFrame:
    path = PROCESSED / "orders.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["purchased_at"] = pd.to_datetime(df["purchased_at"])
    for col in ("is_late", "low_review"):
        df[col] = df[col].astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_routes() -> pd.DataFrame:
    path = PROCESSED / "route_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    out = pd.read_csv(path)
    out["route"] = out["route"].str.replace(" -> ", " → ", regex=False)  # match the simulation labels
    return out


@st.cache_data(show_spinner=False)
def load_ame() -> tuple[float, float, float]:
    """Average marginal effect of lateness on P(1–2 stars), from notebook 03."""
    path = TABLES / "ame_is_late.csv"
    if not path.exists():
        return 0.30, 0.28, 0.32
    row = pd.read_csv(path).iloc[0]
    return float(row.ame), float(row.ci_low), float(row.ci_high)


@st.cache_data(show_spinner=False)
def dose_response(_df: pd.DataFrame) -> pd.DataFrame:
    from statsmodels.stats.proportion import proportion_confint

    rows = []
    for bucket in BUCKET_LABELS:
        part = _df[_df["delay_bucket"].astype(str) == bucket]
        if not len(part):
            continue
        k, n = int(part.low_review.sum()), len(part)
        lo, hi = proportion_confint(k, n, method="wilson")
        rows.append({
            "bucket": bucket, "label": BUCKET_LABELS[bucket], "orders": n,
            "low_rate": k / n * 100, "ci_low": lo * 100, "ci_high": hi * 100,
            "mean_review": part.review_score.mean(),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def route_actuals(_df: pd.DataFrame, min_orders: int) -> tuple[pd.DataFrame, dict]:
    single = _df[_df.n_sellers == 1]
    routes = (
        single.groupby(["seller_state", "customer_state"])
        .agg(orders=("order_id", "size"),
             current_promise=("promised_days", "median"),
             current_late=("is_late", "mean"))
        .reset_index()
    )
    routes = routes[routes.orders >= min_orders].copy()
    routes["route"] = routes.seller_state + " → " + routes.customer_state
    keep = set(zip(routes.seller_state, routes.customer_state))
    single = single[[(s, c) in keep for s, c in zip(single.seller_state, single.customer_state)]]
    actuals = {k: g.actual_days.to_numpy() for k, g in single.groupby(["seller_state", "customer_state"])}
    return routes, actuals


@st.cache_data(show_spinner=False)
def simulate(target: float, min_orders: int) -> pd.DataFrame:
    """Required promise per route = ceil((1 − target) quantile of actual days)."""
    routes, actuals = route_actuals(load_orders(), min_orders)
    out = []
    for row in routes.itertuples():
        actual = actuals[(row.seller_state, row.customer_state)]
        required = int(np.ceil(np.quantile(actual, 1 - target)))
        out.append({
            "route": row.route,
            "orders": row.orders,
            "current_promise": row.current_promise,
            "required_promise": required,
            "extra_days": required - row.current_promise,
            "current_late": row.current_late,
            "achieved_late": float((actual > required).mean()),
        })
    res = pd.DataFrame(out)
    if res.empty:
        return res
    res["late_avoided"] = (res.current_late - res.achieved_late).clip(lower=0) * res.orders
    return res


# ------------------------------------------------------------------------ helpers
def section(num: int, title: str, blurb: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="chip">{num}</span><h2>{title}</h2></div>'
        f'<p class="blurb">{blurb}</p>',
        unsafe_allow_html=True,
    )


def tidy(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=12, b=8), showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family=FONT, size=13, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d4d4d8")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# -------------------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Olist Brazilian marketplace · 2017-01 to 2018-08 · delivered orders</div>
      <h1>Delivery Promise Optimization</h1>
      <p>How should a marketplace set its delivery promise, and what do late deliveries
      really cost in customer satisfaction?</p>
    </div>
    """,
    unsafe_allow_html=True,
)

df = load_orders()
if df.empty:
    st.error(
        "No processed data found. From the project root run:\n\n"
        "```\npython src/download_data.py\npython src/build_dataset.py\n```\n\n"
        "then refresh."
    )
    st.stop()

routes = load_routes()
AME, AME_LO, AME_HI = load_ame()

# ---------------------------------------------------------------------- KPI cards
late_rate = df.is_late.mean() * 100
low_late = df.loc[df.is_late, "low_review"].mean() * 100
low_ontime = df.loc[~df.is_late, "low_review"].mean() * 100

st.write("")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Orders analysed", f"{len(df):,}", border=True)
c2.metric("Delivered late", f"{late_rate:.1f}%", border=True)
c3.metric("1–2 stars when late", f"{low_late:.1f}%",
          f"{low_late / low_ontime:.1f}× the on-time rate", delta_color="inverse", border=True)
c4.metric("1–2 stars when on time", f"{low_ontime:.1f}%", border=True)
c5.metric("Median promise → actual", f"{df.promised_days.median():.0f} → {df.actual_days.median():.0f} days",
          border=True)

# ------------------------------------------------------------------ dose response
dose = dose_response(df)
by_bucket = dose.set_index("bucket").low_rate.to_dict()
blurb = "Share of orders that earn a 1–2 star review, by how delivery compares with the promised date."
if {"early 0-3d or on time", "late 1-3d", "late 8d+"} <= by_bucket.keys():
    blurb = (
        f"Missing the promise by just 1–3 days lifts the 1–2 star rate from "
        f"{by_bucket['early 0-3d or on time']:.0f}% to {by_bucket['late 1-3d']:.0f}%; "
        f"past a week it reaches {by_bucket['late 8d+']:.0f}%."
    )
section(1, "Lateness is a cliff, not a gradient", blurb)

fig = go.Figure()
fig.add_trace(go.Bar(
    x=dose.label, y=dose.low_rate,
    marker_color=[GOOD if b.startswith("early") else ACCENT for b in dose.bucket],
    error_y=dict(type="data", symmetric=False,
                 array=dose.ci_high - dose.low_rate, arrayminus=dose.low_rate - dose.ci_low,
                 color="#52525b", thickness=1.2, width=5),
    customdata=np.stack([dose.orders, dose.mean_review], axis=-1),
    hovertemplate="<b>%{x}</b><br>1–2 star rate %{y:.1f}%<br>orders %{customdata[0]:,.0f}"
                  "<br>mean score %{customdata[1]:.2f}<extra></extra>",
    width=0.55,
))
fig.add_trace(go.Scatter(
    x=dose.label, y=dose.ci_high, mode="text", text=[f"{v:.1f}%" for v in dose.low_rate],
    textposition="top center", textfont=dict(size=13, color=INK), hoverinfo="skip",
))
tidy(fig, 360)
fig.update_yaxes(title_text="orders with 1–2 stars (%)", range=[0, float(dose.ci_high.max()) * 1.18])
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
st.caption("Bars show the rate with 95% Wilson intervals. Descriptive, not causal: the project’s fixed-effects "
           "models in the notebooks shrink the odds ratio by almost nothing, but unmeasured seller and product "
           "quality remain.")

# ------------------------------------------------------------------------ routes
section(2, "The promise breaks on a few long corridors",
        "Late rate by seller state and customer state, single-seller orders on routes with at least 100 orders.")
if routes.empty:
    st.info("Route metrics missing — rerun `python src/build_dataset.py`.")
else:
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        top_sellers = [s for s in df.seller_state.value_counts().index if s in set(routes.seller_state)][:10]
        top_customers = [s for s in df.customer_state.value_counts().index if s in set(routes.customer_state)][:14]
        pivot = (
            routes.pivot_table(index="seller_state", columns="customer_state",
                               values="late_rate_pct", aggfunc="mean")
            .reindex(index=top_sellers, columns=top_customers)
        )
        heat = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index, xgap=2, ygap=2, hoverongaps=False,
            colorscale=[[0, "#fdf2e9"], [0.35, "#f4a582"], [0.7, "#c2410c"], [1, "#7c2d12"]],
            zmin=0, texttemplate="%{z:.0f}", textfont=dict(size=11),
            colorbar=dict(title=dict(text="late %", side="top"), thickness=10, len=0.9),
            hovertemplate="seller %{y} → customer %{x}<br>late rate %{z:.1f}%<extra></extra>",
        ))
        tidy(heat, 388)
        heat.update_xaxes(title_text="customer state", side="bottom")
        heat.update_yaxes(title_text="seller state", autorange="reversed", showgrid=False)
        st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**Ten highest late rates**")
        worst = routes.nlargest(10, "late_rate_pct")[
            ["route", "orders", "median_promised_days", "late_rate_pct", "low_review_rate_pct"]
        ]
        st.dataframe(
            worst, hide_index=True, width="stretch", height=388,
            column_config={
                "route": st.column_config.TextColumn("Route"),
                "orders": st.column_config.NumberColumn("Orders", format="%d"),
                "median_promised_days": st.column_config.NumberColumn("Promise (d)", format="%d"),
                "late_rate_pct": st.column_config.ProgressColumn(
                    "Late rate", format="%.1f%%", min_value=0,
                    max_value=float(np.ceil(worst.late_rate_pct.max() / 5) * 5)),
                "low_review_rate_pct": st.column_config.NumberColumn("1–2 stars", format="%.1f%%"),
            },
        )
    st.caption("Routes with padded promises sit low on the heatmap but may be paying for it in conversion, "
               "a cost this dataset cannot see.")

# ------------------------------------------------------------------------ policy
section(3, "Cap the worst routes; don’t pad everyone",
        "For each route, the required promise is the (1 − target) quantile of its actual delivery days, "
        "rounded up to whole days. This is an in-sample counterfactual: delivery times are assumed not to "
        "change when the promise does.")

with st.container(border=True):
    s1, s2 = st.columns(2, gap="large")
    target = s1.slider("Target late rate per route (%)", 1, 20, 10, step=1) / 100
    min_orders = s2.slider("Minimum orders per route", 100, 500, 100, step=50)

sim = simulate(target, min_orders)
if sim.empty:
    st.warning("No routes meet that order floor. Lower the minimum orders per route.")
    st.stop()

total = sim.orders.sum()
before = float((sim.current_late * sim.orders).sum() / total)
after = float((sim.achieved_late * sim.orders).sum() / total)
avg_extra = float((sim.extra_days.clip(lower=0) * sim.orders).sum() / total)
avoided = float(sim.late_avoided.sum() / total * 10_000)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg promise increase", f"+{avg_extra:.2f} days", border=True)
k2.metric("Late rate", f"{after * 100:.1f}%", f"{(after - before) * 100:+.1f} pp vs {before * 100:.1f}%",
          delta_color="inverse", border=True)
k3.metric("Late orders avoided / 10k", f"{avoided:,.0f}", border=True)
k4.metric("1–2 star reviews avoided / 10k", f"{avoided * AME:,.0f}",
          f"95% CI {avoided * AME_LO:,.0f}–{avoided * AME_HI:,.0f}", delta_color="off", border=True)

chart = sim[sim.extra_days > 0].sort_values("late_avoided", ascending=False).head(15).iloc[::-1]
if chart.empty:
    st.info("At this target every route already meets it, so no promises change.")
else:
    st.markdown(f"**Where the gain comes from** — top routes at a {target:.0%} target")
    fig2 = go.Figure(go.Bar(
        x=chart.late_avoided, y=chart.route, orientation="h", marker_color=ACCENT, width=0.65,
        text=[f"+{d:.0f} d" for d in chart.extra_days], textposition="outside", cliponaxis=False,
        customdata=np.stack([chart.extra_days, chart.current_late * 100, chart.achieved_late * 100,
                             chart.orders], axis=-1),
        hovertemplate="<b>%{y}</b><br>late orders avoided %{x:.0f} of %{customdata[3]:,.0f}"
                      "<br>promise +%{customdata[0]:.0f} days"
                      "<br>late rate %{customdata[1]:.0f}% → %{customdata[2]:.0f}%<extra></extra>",
    ))
    tidy(fig2, max(260, 28 * len(chart) + 60))
    fig2.update_xaxes(title_text="late orders avoided at this route’s volume", gridcolor=GRID, showgrid=True)
    fig2.update_yaxes(showgrid=False)
    st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
    st.caption("Labels show the extra promised days each route would need.")

if avg_extra > 0:
    breakeven = (avoided * AME) / (10_000 * avg_extra)
    st.markdown(
        f'<div class="note"><b>Cost side.</b> The data cannot price a longer promise. This policy breaks even '
        f"only if each extra promised day costs less than <b>{breakeven:.2%}</b> of conversion, and that "
        f"assumes one avoided low review equals one saved order.</div>",
        unsafe_allow_html=True,
    )

with st.expander("Route-by-route simulation"):
    detail = sim.sort_values("late_avoided", ascending=False)[
        ["route", "orders", "current_promise", "required_promise", "extra_days",
         "current_late", "achieved_late", "late_avoided"]
    ]
    st.dataframe(
        detail, hide_index=True, width="stretch",
        column_config={
            "route": "Route", "orders": st.column_config.NumberColumn("Orders", format="%d"),
            "current_promise": st.column_config.NumberColumn("Current promise (d)", format="%.0f"),
            "required_promise": st.column_config.NumberColumn("Required promise (d)", format="%d"),
            "extra_days": st.column_config.NumberColumn("Change (d)", format="%+.0f"),
            "current_late": st.column_config.NumberColumn("Late now", format="percent"),
            "achieved_late": st.column_config.NumberColumn("Late after", format="percent"),
            "late_avoided": st.column_config.NumberColumn("Late orders avoided", format="%.0f"),
        },
    )

with st.expander("Caveats — what this page cannot claim"):
    st.markdown(
        """
- **Observational data.** Lateness is associated with lower reviews; product quality, seller communication and
  stockouts are not measured.
- **Reviews, not retention.** Only about 3% of customers ever order twice, so this page prices lost reviews,
  not lost customers.
- **No conversion data.** Olist has no impressions or sessions, so the cost of a longer promise is a break-even,
  not an estimate.
- **In-sample simulation.** Required promises use the same deliveries that are being graded. A 2017→2018 holdout
  lands near the target in aggregate, but individual routes can drift badly, so promises need regular re-fitting.
  If sellers respond to a looser promise by shipping later, the gains shrink.
- **One marketplace, 2017–2018, delivered orders only.** The method transfers; the coefficients and route list do not.
- **Route floor of 100 orders.** With fewer orders the 90th percentile is one parcel, not a rate.
        """
    )

st.divider()
st.caption("Data: Olist Brazilian E-Commerce Public Dataset. Built with DuckDB, statsmodels, Plotly and Streamlit.")
