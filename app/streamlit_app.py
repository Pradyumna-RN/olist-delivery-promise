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
LINE = "#e4e4e7"
GRID = "#eceff1"

BUCKET_LABELS = {
    "early 4+d": "Early 4+ days",
    "early 0-3d or on time": "Early 0–3 days / on time",
    "late 1-3d": "Late 1–3 days",
    "late 4-7d": "Late 4–7 days",
    "late 8d+": "Late 8+ days",
}
MODES = {
    "cap": "Cap: fix only routes above the target",
    "reset": "Reset: set every route to the target (diagnostic)",
}

st.set_page_config(
    page_title="Delivery Promise Optimization — Olist",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Note: no global font override, it would also replace Streamlit's icon font.
st.markdown(
    f"""
    <style>
      .block-container {{ max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }}
      #MainMenu, footer {{ visibility: hidden; }}
      header[data-testid="stHeader"] {{ background: transparent; }}

      .eyebrow {{ font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; }}
      .hero h1 {{ font-size: 2.15rem; line-height: 1.15; margin: .25rem 0 .35rem 0; padding: 0; color: {INK}; }}
      .hero p {{ color: {MUTED}; font-size: 1.02rem; margin: 0; max-width: 62ch; }}

      .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
               gap: .8rem; margin: 1.1rem 0 .2rem 0; }}
      .kpi {{ border: 1px solid {LINE}; border-radius: 10px; padding: .8rem 1rem .85rem 1rem; background: #fafafa; }}
      .kpi .l {{ font-size: .78rem; color: {MUTED}; }}
      .kpi .v {{ font-size: 1.65rem; font-weight: 600; line-height: 1.25; color: {INK}; margin-top: .1rem; }}
      .kpi .s {{ font-size: .78rem; color: {MUTED}; margin-top: .1rem; min-height: 1.1em; }}
      .kpi.bad .s {{ color: {ACCENT}; }}
      .kpi.good .s {{ color: {GOOD}; }}

      .sec {{ display: flex; align-items: center; gap: .65rem; margin: 2.4rem 0 .15rem 0; }}
      .sec h2 {{ font-size: 1.35rem; margin: 0; padding: 0; color: {INK}; }}
      .chip {{ background: {ACCENT}; color: white; font-weight: 600; font-size: .8rem; flex: none;
               width: 1.55rem; height: 1.55rem; border-radius: 50%;
               display: inline-flex; align-items: center; justify-content: center; }}
      .blurb {{ color: {MUTED}; margin: 0 0 .4rem 2.2rem; max-width: 80ch; }}

      .note {{ border-left: 3px solid {NEUTRAL}; padding: .15rem 0 .15rem .8rem; color: {MUTED};
               font-size: .9rem; margin: .8rem 0 1rem 0; }}
      .note b {{ color: {INK}; }}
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
    out["route"] = out["route"].str.replace(" -> ", " → ", regex=False)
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
def simulate(target: float, min_orders: int, mode: str) -> pd.DataFrame:
    """Same rule as notebook 04.

    required promise = ceil((1 − target) quantile of the route's actual days).
    mode "cap":   routes already at or under the target are left alone.
    mode "reset": every route is set to its required promise (a diagnostic).
    """
    routes, actuals = route_actuals(load_orders(), min_orders)
    out = []
    for row in routes.itertuples():
        actual = actuals[(row.seller_state, row.customer_state)]
        current_promise = float(row.current_promise)
        if mode == "cap" and row.current_late <= target:
            required, achieved = current_promise, float(row.current_late)
        else:
            required = float(np.ceil(np.quantile(actual, 1 - target)))
            achieved = float((actual > required).mean())
        out.append({
            "route": row.route, "orders": int(row.orders),
            "current_promise": current_promise, "required_promise": required,
            "extra_days": required - current_promise,
            "current_late": float(row.current_late), "achieved_late": achieved,
        })
    res = pd.DataFrame(out)
    if not res.empty:
        res["late_avoided"] = (res.current_late - res.achieved_late) * res.orders
    return res


# ------------------------------------------------------------------------ helpers
def kpi_row(items: list[tuple[str, str, str, str]]) -> None:
    """items: (label, value, sub, tone) with tone in {'', 'bad', 'good'}."""
    cards = "".join(
        f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div>'
        f'<div class="s">{sub}</div></div>'
        for label, value, sub, tone in items
    )
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def section(num: int, title: str, blurb: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="chip">{num}</span><h2>{title}</h2></div>'
        f'<p class="blurb">{blurb}</p>',
        unsafe_allow_html=True,
    )


def tidy(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d4d4d8")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


NO_BAR = {"displayModeBar": False}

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

kpi_row([
    ("Orders analysed", f"{len(df):,}", "delivered, 2017-01 to 2018-08", ""),
    ("Delivered late", f"{late_rate:.1f}%", "after the estimated date", ""),
    ("1–2 stars when late", f"{low_late:.1f}%", f"{low_late / low_ontime:.1f}× the on-time rate", "bad"),
    ("1–2 stars when on time", f"{low_ontime:.1f}%", "baseline", "good"),
    ("Median promise vs actual", f"{df.promised_days.median():.0f} vs {df.actual_days.median():.0f} d",
     "promised vs delivered", ""),
])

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
    x=dose.label, y=dose.low_rate, width=0.55,
    marker_color=[GOOD if b.startswith("early") else ACCENT for b in dose.bucket],
    error_y=dict(type="data", symmetric=False,
                 array=dose.ci_high - dose.low_rate, arrayminus=dose.low_rate - dose.ci_low,
                 color="#52525b", thickness=1.2, width=5),
    customdata=np.stack([dose.orders, dose.mean_review], axis=-1),
    hovertemplate="<b>%{x}</b><br>1–2 star rate %{y:.1f}%<br>orders %{customdata[0]:,.0f}"
                  "<br>mean score %{customdata[1]:.2f}<extra></extra>",
))
fig.add_trace(go.Scatter(
    x=dose.label, y=dose.ci_high, mode="text", text=[f"{v:.1f}%" for v in dose.low_rate],
    textposition="top center", textfont=dict(size=13, color=INK), hoverinfo="skip",
))
tidy(fig, 340)
fig.update_yaxes(title_text="orders with 1–2 stars (%)", range=[0, float(dose.ci_high.max()) * 1.1])
st.plotly_chart(fig, width="stretch", config=NO_BAR)
st.caption("Bars show the rate with 95% Wilson intervals. Descriptive, not causal: route and seller fixed effects in "
           "the notebooks barely move the odds ratio, but unmeasured product and seller quality remain.")

# ------------------------------------------------------------------------ routes
section(2, "The promise breaks on a few long corridors",
        "Late rate by seller state and customer state, single-seller orders, routes with at least 100 orders.")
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
            colorbar=dict(title=dict(text="late %", side="top"), thickness=10, len=0.85, y=0.45),
            hovertemplate="seller %{y} → customer %{x}<br>late rate %{z:.1f}%<extra></extra>",
        ))
        tidy(heat, 400)
        heat.update_xaxes(title_text="customer state", side="top", showgrid=False)
        heat.update_yaxes(title_text="seller state", autorange="reversed", showgrid=False)
        st.plotly_chart(heat, width="stretch", config=NO_BAR)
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
        "For each route the required promise is the (1 − target) quantile of its actual delivery days, rounded up. "
        "This is an in-sample counterfactual: delivery times are assumed not to change when the promise does.")

with st.container(border=True):
    mode_label = st.radio("Policy", list(MODES.values()), horizontal=True)
    s1, s2 = st.columns(2, gap="large")
    target = s1.slider("Target late rate per route (%)", 1, 20, 10, step=1) / 100
    min_orders = s2.slider("Minimum orders per route", 100, 500, 100, step=50)
mode = next(k for k, v in MODES.items() if v == mode_label)

sim = simulate(target, min_orders, mode)
if sim.empty:
    st.warning("No routes meet that order floor. Lower the minimum orders per route.")
    st.stop()

total = int(sim.orders.sum())
before = float((sim.current_late * sim.orders).sum() / total)
after = float((sim.achieved_late * sim.orders).sum() / total)
avg_change = float((sim.extra_days * sim.orders).sum() / total)
avoided = float(sim.late_avoided.sum() / total * 10_000)
changed = int((sim.extra_days != 0).sum())

kpi_row([
    ("Routes changed", f"{changed} of {len(sim)}", f"{int((sim.extra_days > 0).sum())} padded · "
     f"{int((sim.extra_days < 0).sum())} shortened", ""),
    ("Avg promise change", f"{avg_change:+.2f} days", "order-weighted, network-wide", ""),
    ("Late rate", f"{after * 100:.1f}%", f"from {before * 100:.1f}% ({(after - before) * 100:+.1f} pp)",
     "good" if after < before else "bad"),
    ("Late orders avoided / 10k", f"{avoided:,.0f}",
     "per 10,000 orders" if avoided > 0 else "negative: more late orders than today",
     "good" if avoided > 0 else "bad"),
    ("1–2 star reviews avoided / 10k", f"{avoided * AME:,.0f}",
     f"95% CI {avoided * AME_LO:,.0f} to {avoided * AME_HI:,.0f}", "good" if avoided > 0 else "bad"),
])

if mode == "cap":
    chart = sim[sim.extra_days > 0].sort_values("late_avoided", ascending=False).head(15).iloc[::-1]
    if chart.empty:
        st.info("At this target every route already meets it, so no promises change.")
    else:
        st.markdown(f"**Where the gain comes from**, top routes at a {target:.0%} target")
        fig2 = go.Figure(go.Bar(
            x=chart.late_avoided, y=chart.route, orientation="h", marker_color=ACCENT, width=0.65,
            text=[f"+{d:.0f} d" for d in chart.extra_days], textposition="outside", cliponaxis=False,
            customdata=np.stack([chart.extra_days, chart.current_late * 100, chart.achieved_late * 100,
                                 chart.orders], axis=-1),
            hovertemplate="<b>%{y}</b><br>late orders avoided %{x:.0f} of %{customdata[3]:,.0f}"
                          "<br>promise +%{customdata[0]:.0f} days"
                          "<br>late rate %{customdata[1]:.0f}% → %{customdata[2]:.0f}%<extra></extra>",
        ))
        tidy(fig2, max(260, 27 * len(chart) + 70))
        fig2.update_xaxes(title_text="late orders avoided at this route’s volume", showgrid=True, gridcolor=GRID)
        fig2.update_yaxes(showgrid=False)
        st.plotly_chart(fig2, width="stretch", config=NO_BAR)
        st.caption("Labels show the extra promised days each route would need.")
else:
    chart = sim.reindex(sim.extra_days.abs().sort_values(ascending=False).index).head(15).iloc[::-1]
    st.markdown("**Promise change by route**, largest moves")
    fig2 = go.Figure(go.Bar(
        x=chart.extra_days, y=chart.route, orientation="h", width=0.65,
        marker_color=[ACCENT if d > 0 else GOOD for d in chart.extra_days],
        text=[f"{d:+.0f} d" for d in chart.extra_days], textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>promise change %{x:+.0f} days<extra></extra>",
    ))
    tidy(fig2, max(260, 27 * len(chart) + 70))
    fig2.update_xaxes(title_text="change in promised days (orange = longer, teal = shorter)",
                      showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor="#a1a1aa")
    fig2.update_yaxes(showgrid=False)
    st.plotly_chart(fig2, width="stretch", config=NO_BAR)

if mode == "cap" and avg_change > 0:
    breakeven = (avoided * AME) / (10_000 * avg_change)
    st.markdown(
        f'<div class="note"><b>Cost side.</b> The data cannot price a longer promise. This policy breaks even '
        f"only if each extra promised day costs less than <b>{breakeven:.2%}</b> of conversion, and that "
        f"assumes one avoided low review equals one saved order.</div>",
        unsafe_allow_html=True,
    )
elif mode == "reset":
    st.markdown(
        '<div class="note"><b>Diagnostic only.</b> Resetting every route shortens promises on padded routes, '
        "which raises the late rate. It shows how much slack the network carries, but shortening is a "
        "conversion bet that this dataset cannot evaluate.</div>",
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
            "required_promise": st.column_config.NumberColumn("Required promise (d)", format="%.0f"),
            "extra_days": st.column_config.NumberColumn("Change (d)", format="%+.0f"),
            "current_late": st.column_config.NumberColumn("Late now", format="percent"),
            "achieved_late": st.column_config.NumberColumn("Late after", format="percent"),
            "late_avoided": st.column_config.NumberColumn("Late orders avoided", format="%.0f"),
        },
    )

with st.expander("Caveats: what this page cannot claim"):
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
