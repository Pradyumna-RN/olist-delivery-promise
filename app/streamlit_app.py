"""
streamlit_app.py — one page: the dose-response, the route map, the promise lever.

Run locally:
    streamlit run app/streamlit_app.py

Reads the artifacts built by `python src/build_dataset.py` and the notebooks.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"

ACCENT = "#c2410c"
GOOD = "#0f766e"
INK = "#1b1b1f"
MUTED = "#6b6b76"

st.set_page_config(
    page_title="Late Delivery, Lost Customers — Olist",
    page_icon="📦",
    layout="wide",
)


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_orders() -> pd.DataFrame:
    path = PROCESSED / "orders.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["purchased_at"] = pd.to_datetime(df["purchased_at"])
    return df


@st.cache_data(show_spinner=False)
def load_routes() -> pd.DataFrame:
    path = PROCESSED / "route_metrics.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_ame() -> tuple[float, float, float]:
    path = TABLES / "ame_is_late.csv"
    if not path.exists():
        return 0.30, 0.28, 0.32
    row = pd.read_csv(path).iloc[0]
    return float(row.ame), float(row.ci_low), float(row.ci_high)


@st.cache_data(show_spinner=False)
def dose_response(df: pd.DataFrame) -> pd.DataFrame:
    from statsmodels.stats.proportion import proportion_confint

    order = ["early 4+d", "early 0-3d or on time", "late 1-3d", "late 4-7d", "late 8d+"]
    rows = []
    for bucket in order:
        part = df[df["delay_bucket"].astype(str) == bucket]
        if not len(part):
            continue
        k, n = int(part.low_review.sum()), len(part)
        lo, hi = proportion_confint(k, n, method="wilson")
        rows.append({
            "bucket": bucket, "orders": n, "low_rate": k / n * 100,
            "ci_low": lo * 100, "ci_high": hi * 100,
            "mean_review": part.review_score.mean(),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def route_actuals(df: pd.DataFrame, min_orders: int) -> tuple[pd.DataFrame, dict]:
    single = df[df.n_sellers == 1]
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
    df = load_orders()
    routes, actuals = route_actuals(df, min_orders)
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
    res["late_avoided"] = (res.current_late - res.achieved_late).clip(lower=0) * res.orders
    return res


# -------------------------------------------------------------------------- header
st.markdown(
    f"""
    <div style="border-left:4px solid {ACCENT}; padding:0.1rem 0 0.1rem 1rem; margin-bottom:0.4rem;">
      <div style="font-size:0.8rem; letter-spacing:0.08em; text-transform:uppercase; color:{MUTED};">
        Olist Brazilian marketplace · 2017-01 to 2018-08 · delivered orders only
      </div>
      <h1 style="margin:0.2rem 0 0.2rem 0; font-size:2rem;">Late Delivery, Lost Customers</h1>
      <div style="color:{MUTED}; font-size:1rem;">
        How should the marketplace set its delivery promise, and what do late deliveries really cost in satisfaction?
      </div>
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

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Orders analysed", f"{len(df):,}")
c2.metric("Late orders", f"{late_rate:.1f}%")
c3.metric("Low reviews · late", f"{low_late:.1f}%", f"+{low_late - low_ontime:.1f} pp", delta_color="inverse")
c4.metric("Low reviews · on time", f"{low_ontime:.1f}%")
c5.metric("Median promise", f"{df.promised_days.median():.0f} days",
          f"actual {df.actual_days.median():.0f} days", delta_color="off")

st.caption(
    f"Late = delivered after the estimated date, compared at **date** level. "
    f"Low review = 1–2 stars. Single-seller orders make up {df.n_sellers.eq(1).mean():.0%} of the table."
)

# ------------------------------------------------------------------ dose response
st.subheader("1 · What lateness costs")
dose = dose_response(df)
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=dose.bucket, y=dose.low_rate, mode="lines+markers",
    line=dict(color=INK, width=1.4), marker=dict(size=10, color=[GOOD if "early" in b else ACCENT for b in dose.bucket]),
    error_y=dict(type="data", symmetric=False,
                 array=dose.ci_high - dose.low_rate, arrayminus=dose.low_rate - dose.ci_low,
                 color=MUTED, thickness=1.2, width=4),
    customdata=np.stack([dose.orders, dose.mean_review], axis=-1),
    hovertemplate="%{x}<br>low-review rate %{y:.1f}%<br>orders %{customdata[0]:,.0f}<br>mean score %{customdata[1]:.2f}<extra></extra>",
))
fig.update_layout(
    height=380, margin=dict(l=10, r=10, t=30, b=10),
    yaxis_title="orders with 1–2 stars (%)", xaxis_title="delivery vs promise",
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis=dict(gridcolor="#e6e6ea", range=[0, max(dose.ci_high) * 1.15]),
    xaxis=dict(gridcolor="#f2f2f5"),
    showlegend=False,
)
st.plotly_chart(fig, use_container_width=True)
st.caption(
    f"Late orders are **{low_late / low_ontime:.1f}×** as likely to draw a 1–2 star review. "
    "The first late day does most of the damage; the chart is descriptive, not causal."
)

st.divider()

# ------------------------------------------------------------------------ routes
st.subheader("2 · Where the promise breaks")
if routes.empty:
    st.info("Route metrics missing — rerun `python src/build_dataset.py`.")
else:
    left, right = st.columns([1.15, 1])
    with left:
        top_sellers = [s for s in df.seller_state.value_counts().index if s in routes.seller_state.unique()][:10]
        top_customers = [s for s in df.customer_state.value_counts().index if s in routes.customer_state.unique()][:14]
        pivot = (
            routes.pivot_table(index="seller_state", columns="customer_state",
                               values="late_rate_pct", aggfunc="mean")
            .reindex(index=top_sellers, columns=top_customers)
        )
        heat = px.imshow(
            pivot, text_auto=".0f", aspect="auto",
            color_continuous_scale=["#f7f7f9", "#f4a582", "#c2410c", "#7c2d12"],
            labels=dict(x="customer state", y="seller state", color="late %"),
        )
        heat.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                           coloraxis_colorbar=dict(title="late %"))
        st.plotly_chart(heat, use_container_width=True)
    with right:
        worst = routes.nlargest(10, "late_rate_pct")[
            ["route", "orders", "median_promised_days", "late_rate_pct", "low_review_rate_pct"]
        ]
        st.markdown("**Highest late rates** (routes with ≥100 orders)")
        st.dataframe(
            worst.rename(columns={
                "route": "Route", "orders": "Orders", "median_promised_days": "Promise (d)",
                "late_rate_pct": "Late %", "low_review_rate_pct": "Low review %"}),
            hide_index=True, use_container_width=True, height=360,
        )
    st.caption(
        "Long-distance corridors carry the lateness. Routes with padded promises sit low on the heatmap "
        "but may be paying for it in conversion — a cost this dataset cannot see."
    )

st.divider()

# ------------------------------------------------------------------------ policy
st.subheader("3 · The promise lever")
st.markdown(
    "Move the target late rate. For each route, the required promise is the **(1 − target) quantile of that route's "
    "actual delivery days**, rounded up to whole days. This is an in-sample counterfactual: it assumes delivery "
    "times do not change when the promise does."
)

min_orders = st.slider("Minimum orders per route", 50, 500, 100, step=50)
target = st.slider("Target late rate (%)", 1, 20, 10, step=1) / 100

sim = simulate(target, min_orders)
total = sim.orders.sum()
before = float((sim.current_late * sim.orders).sum() / total)
after = float((sim.achieved_late * sim.orders).sum() / total)
avg_extra = float((sim.extra_days.clip(lower=0) * sim.orders).sum() / total)
avoided = float(sim.late_avoided.sum() / total * 10_000)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Avg promise increase", f"+{avg_extra:.1f} days")
k2.metric("Late rate", f"{after * 100:.1f}%", f"{(after - before) * 100:+.1f} pp", delta_color="inverse")
k3.metric("Late orders avoided / 10k", f"{avoided:,.0f}")
k4.metric("Low reviews avoided / 10k",
          f"{avoided * AME:,.0f}",
          f"[{avoided * AME_LO:,.0f}, {avoided * AME_HI:,.0f}]",
          delta_color="off")

sim["low_reviews_avoided"] = sim.late_avoided * AME
chart = sim[sim.extra_days > 0].sort_values("late_avoided", ascending=False).head(20).iloc[::-1]
fig2 = go.Figure(go.Bar(
    x=chart.late_avoided, y=chart.route, orientation="h",
    marker_color=ACCENT,
    customdata=np.stack([chart.extra_days, chart.current_late * 100, chart.achieved_late * 100], axis=-1),
    hovertemplate="%{y}<br>late orders avoided %{x:.0f}<br>+%{customdata[0]:.0f} promised days<br>"
                  "late %{customdata[1]:.0f}% → %{customdata[2]:.0f}%<extra></extra>",
))
fig2.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                   xaxis_title="late orders avoided (at this route's volume)",
                   plot_bgcolor="white", paper_bgcolor="white",
                   yaxis=dict(gridcolor="white"), xaxis=dict(gridcolor="#e6e6ea"))
st.markdown(f"**Routes contributing most of the gain at a {target:.0%} target**")
st.plotly_chart(fig2, use_container_width=True)

breakeven = (avoided * AME) / (10_000 * avg_extra) if avg_extra else float("nan")
st.caption(
    f"Cost side: the data cannot price a longer promise. This policy breaks even only if each extra promised day "
    f"costs less than **{breakeven:.2%}** of conversion — and that assumes one avoided low review equals one saved order."
)

with st.expander("Caveats — what this page cannot claim"):
    st.markdown(
        """
- **Observational data.** Lateness is associated with lower reviews; product quality, seller communication and
  stockouts are not measured.
- **No conversion data.** Olist has no impressions or sessions, so the cost of a longer promise is an assumption,
  shown as a break-even, not an estimate.
- **In-sample simulation.** Required promises use the same deliveries that are being graded. If sellers respond to
  a looser promise by shipping later, the gains shrink.
- **One marketplace, 2017–2018, delivered orders only.** Generalisation is limited; the method is the transferable part.
- **Route floor of 100 orders.** With fewer orders the 90th percentile is one parcel, not a rate.
        """
    )

st.caption("Data: Olist Brazilian E-Commerce Public Dataset (public). Built with DuckDB, statsmodels and Streamlit.")
