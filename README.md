# Delivery Promise Optimization: Olist E-Commerce

> **Result in three lines:** late deliveries draw 1–2 star reviews **62%** of the time versus **9%** on time (odds ratio 15.8, unchanged under route and seller fixed effects). The damage is a cliff in the first week late, not a gradient. Capping the worst routes at a 10% late rate costs **+0.76 promised days** network-wide; blanket padding is not supported by this data.

![Streamlit app — dose-response, route heatmap and the promise lever](assets/streamlit-app.png)

> **Dataset:** the public **Olist Brazilian E-Commerce** dataset — 99,441 orders placed 2016–2018 across a real marketplace, with delivery timestamps, review scores, product attributes, seller and customer locations. The mirror used is the official `olist/work-at-olist-data` GitHub repository; no Kaggle credentials were needed. See [Caveats](#caveats).

**Business question:** the marketplace sets a delivery estimate on every order. When it misses, the customer is angry — but how angry, on which routes, and what would it cost to promise better? In short: **how should a marketplace set its delivery promise, and what do late deliveries actually cost in satisfaction?**

**Stack:** DuckDB SQL → Python (pandas, statsmodels) → Jupyter → Streamlit

**95,344 delivered orders · 6.7% late · 62.4% of late orders get 1–2 stars · 69 routes ≥100 orders**

---

## TL;DR: the five findings

1. **Lateness is a satisfaction cliff, not a gradient.** The near-boundary bucket (early 0–3 days or exactly on time) draws a 1–2 star review **11.5%** of the time; all on-time orders pooled are **9.25%**, because the large early-by-4+-days group sits at **9.1%**. One to three days late: **32.2%**. Four to seven days late: **67.6%**. Past a week it plateaus at **79.3%** — and that 8+-day tail is the real driver: 43.6% of late orders but 55.3% of late low reviews.
2. **The damage is huge and it survives controls.** Late orders get 1–2 stars **62.4%** of the time versus **9.25%** on time (6.7×). A controlled logistic regression gives an odds ratio of **15.8** [14.9, 16.7] — barely below the raw **16.3** — and an average marginal effect of **50.9 pp** [49.7, 52.1]. Adding route fixed effects (OR **15.6**) or seller fixed effects (OR **16.6**, large sellers only) barely moves it either. Distance, freight, price, weight, category and month do not explain it away.
3. **6.7% of orders produce 32.5% of all 1–2 star reviews.** Late orders are a small operational failure and a large reputational one.
4. **The promise is padded in aggregate but misallocated across routes.** Median promise is **24 days** against a **10-day** median delivery. Yet 11 routes are *under*-promised (16,450 orders, **11.6%** late), including **SP → RJ**: 7,925 orders, **14.1%** late, a 25-day promise against its own 31-day 90th percentile. Nine routes are *over*-promised (3,151 orders, **2.8%** late; RS → SP promises 28 days for a 15-day 90th percentile).
5. **Capping the worst routes is cheap; blanket padding is not.** A 10% route-level late target changes 14 routes, adds **0.76 promised days** network-wide and avoids **41 low reviews per 10,000 orders**. A 5% target costs **3.22 days** for **117 per 10,000**. A temporal holdout (fit 2017 → test 2018) lands at **10.10%** for a 10% target in aggregate but misses badly on deteriorating routes, so promises need regular re-fitting. But the break-even conversion loss is only **0.55% per extra promised day** at the 10% cap — this dataset cannot show that padding pays, only what would have to be true.

This project measures **lost reviews, not lost customers**: only **3.0%** of customers ever order twice, so retention cannot be the headline. That check, and what it means, is [below](#what-this-project-cant-say-about-retention).

---

## The findings in detail

### 1. The dose-response is a cliff

| Delivery vs promise | Orders | Share | 1–2 star rate | Mean score |
|---|---:|---:|---:|---:|
| Early by 4+ days | 83,016 | 87.1% | 9.1% | 4.30 |
| Early 0–3 days or on time | 5,967 | 6.3% | 11.5% | 4.11 |
| Late 1–3 days | 1,848 | 1.9% | 32.2% | 3.29 |
| Late 4–7 days | 1,742 | 1.8% | 67.6% | 2.10 |
| Late 8+ days | 2,771 | 2.9% | 79.3% | 1.70 |

The break at zero is the finding. A model that treats delay as a straight line would understate the first late day and overstate the tenth. It is also why the rest of the project models a binary `is_late` and discusses lateness in weeks.

Two clarifications the table needs. First, **11.5% is the near-boundary bucket** (early 0–3 days or delivered exactly on the estimated date), not all on-time orders: pooled on-time is **9.25%**, because 83,016 of the 88,983 on-time orders arrived 4+ days early at a 9.1% rate. Second, **the 8+-day tail drives the binary effect**: it is 2,771 of 6,361 late orders (43.6%) but contributes 2,196 of 3,969 late low reviews (55.3%) — while 1–3 days late, despite being 29.1% of late orders, contributes only 15.0% of late low reviews. Lateness is defined at date level throughout: `delay_days = 0` (arrived on the estimated date) is on time, and `delay_days = 1` is the first late day.

![Dose-response](reports/figures/02_dose_response.png)

### 2. The effect is not a distance or category artefact

- Mann–Whitney on review score: p is effectively zero, but the useful number is **Cliff's delta −0.64** — a large effect by the conventional 0.474 threshold. The whole distribution moves: **53.8%** of late orders get one star, versus **6.6%** of on-time orders.
- Low-review gap: **53.1 pp**, bootstrap interval **[52.0, 54.3]**.
- Controlled logistic regression (distance, log freight, log price, weight, category group, purchase month): odds ratio **15.75** [14.85, 16.71] versus **16.28** [15.40, 17.22] uncontrolled. Pseudo-R² is 0.149.
- Robustness: single-item/single-seller orders OR **19.0**; delays trimmed to p1–p99 OR **14.3**; dropping distance (keeping the 480 geolocation-missing orders) OR **15.5**. The result is not a basket-size or outlier artefact.
- **Route fixed effects** (68 routes with ≥100 orders, 88,397 orders): OR **15.6**. **Seller fixed effects** (197 sellers with ≥100 single-seller orders, 55,387 orders — 58% of volume): OR **16.6**. Within the same route, and within the same large seller, a late order is still roughly sixteen times as likely to draw a 1–2 star review. Seller quality is the obvious confounder a reviewer would raise; this is the direct check, and it does not move the estimate.

Language matters here: lateness is **associated with** a 51-point higher probability of a bad review. Route and seller fixed effects remove a lot of confounding structure, but product quality, seller communication and stockouts are still unmeasured, and a delay can be a symptom of them. The size and robustness justify acting; they do not prove causation.

### 3. The promise problem is allocation, not just length

![Promise length vs late rate by route](reports/figures/04_route_promise_map.png)

| Group | Routes | Orders | Weighted late rate |
|---|---:|---:|---:|
| Exposed (late above median, promise at/below median) | 11 | 16,450 | 11.6% |
| Padded (late below median, promise above median) | 9 | 3,151 | 2.8% |

The single biggest exposure is **SP → RJ**: 7,925 orders, **14.1%** late, 25-day promise, 31-day 90th-percentile delivery. It is also the largest source of avoidable late orders at a 10% cap — **371 of 724** (51%).

![Route heatmap](reports/figures/04_route_heatmap.png)

### 4. What a policy would buy

For a target late rate `T`, the required promise on a route is the `(1 − T)` quantile of that route's actual delivery days, rounded up. The achieved late rate is then recomputed on the rounded promise, not assumed. This is an **in-sample counterfactual**: it assumes delivery times do not respond to the promise.

| Policy | Routes changed | Avg promised-day change (network) | Late rate | Low reviews avoided / 10k | Break-even conversion loss / extra day |
|---|---:|---:|---:|---:|---:|
| Current | — | — | 6.70% | — | — |
| Cap at 10% | 14 (12 padded, 2 shortened) | **+0.76 d** | **5.88%** | **41** | **0.55%** |
| Cap at 5% | 38 (37 padded, 1 shortened) | **+3.22 d** | **4.40%** | **117** | **0.36%** |
| Reset all to 10% | 66 (15 padded, 51 shortened) | **−2.36 d** | 9.39% | −137 | — |
| Reset all to 5% | 63 (39 padded, 24 shortened) | +2.84 d | 4.68% | 103 | — |

The reset rows are the diagnostic. The network *could* shorten promises by an average of **2.4 days** and accept a 9.4% late rate — that is a conversion bet, not a free win. The cap rows are the safe version: buy days only where the route misses the target. Read together, the promise is **not too short everywhere; it is badly allocated**.

The scenario table above is in-sample, so notebook 04 also runs a **temporal holdout**: fit each route's required promise on its **2017** deliveries only (routes with ≥100 fit orders and ≥30 test orders: 48 routes, 47,277 orders in 2018), then apply those promises to **2018**. In aggregate the quantiles transfer well — a 10% target lands at **10.10%** achieved in 2018 and a 5% target at **5.31%**, even though 2018 ran hotter (7.71% late vs 5.58% in 2017 on single-seller orders). At route level they do not: SP → CE, fitted at a 29-day promise for a 10% target, actually ran **20.4%** late in 2018. So the aggregate calibration is trustworthy, but individual route promises must be re-fit and monitored regularly — a one-off setting from last year's quantiles will drift on deteriorating corridors.

The break-even is deliberately conservative in one direction and optimistic in the other. It assumes an avoided low review equals a saved order, which is generous; but 0.55% conversion loss per extra promised day is a demanding bar. Olist has no impressions, carts or sessions, so the honest conclusion is: **fix the exposed routes, then measure conversion**. Do not blanket-pad because reviews improved.

![Policy scenarios](reports/figures/04_policy_scenarios.png)

---

## KPI snapshot

| Metric | Value |
|---|---|
| Orders analysed (2017-01 → 2018-08) | 95,344 |
| Late orders | 6,361 (6.67%) |
| 1–2 star rate, late | 62.40% |
| 1–2 star rate, on time | 9.25% |
| Relative risk | 6.74× |
| Share of all 1–2 star reviews from late orders | 32.5% |
| Median promised / actual delivery | 24 / 10 days |
| Cliff's delta (review score) | −0.64 (large) |
| Controlled OR for lateness | 15.75 [14.85, 16.71] |
| OR with route fixed effects | 15.6 (68 routes) |
| OR with seller fixed effects | 16.6 (197 large sellers) |
| Average marginal effect | 50.9 pp [49.7, 52.1] |
| Holdout (fit 2017 → test 2018), 10% target | 10.10% achieved |
| Routes ≥100 single-seller orders | 69 (93.3% of all orders) |
| Customers with ≥2 orders | 2.97% [2.86, 3.08] |

---

## Recommendations (and the trade-off in each)

| # | Recommendation | Evidence | Trade-off / next step |
|---|---|---|---|
| 1 | **Fix SP → RJ first.** Audit carrier, hub and seller cut-off times on the single largest exposed corridor. | 7,925 orders, 14.1% late, 25-day promise vs 31-day p90; 51% of the 10%-cap gain | Operational fixes may cost less than padding, but the dataset cannot price carrier changes. Run a route pilot. |
| 2 | **Set a 10% route-level late SLO, not a network average.** Pad only routes that miss it, in proportion to volume. | 14 routes changed, +0.76 promised days, 6.70% → 5.88% late, 41 low reviews avoided / 10k | +0.76 days is an average; individual routes gain up to 9 days (SP → AL). Test conversion on those routes first. |
| 3 | **Do not blanket-pad.** The median promise already exceeds the median delivery by 14 days. | 24-day promise vs 10-day actual; resetting all routes at 10% would *cut* 2.4 days but raise late to 9.4% | Shortening is a conversion bet in the opposite direction. Only do it with a controlled test, route by route. |
| 4 | **Instrument conversion before changing any promise.** Treat 0.55%/extra day at the 10% cap as the bar to beat. | Break-even table; no impressions/sessions in Olist | If a day of promise costs more than ~0.55% of conversion, the 10% cap loses money even before discounting the review benefit. |
| 5 | **Use reviews as an order-level early-warning signal, not a churn model.** Alert on the first late scan; do not claim retention savings. | 62.4% vs 9.25% low-review rate; only 3.0% of customers repeat | Retention needs a cohort/longitudinal dataset. This one cannot identify who was “lost”. |
| 6 | **Review the padded routes for promise release, starting with RS → SP.** | 654 orders, 28-day promise, 15-day p90, 1.2% late | Releasing 13 buffer days may lift conversion without hurting CSAT — but the conversion effect is unmeasured. A/B test it. |

---

## Method

The raw CSVs land in `data/raw/` and load into a persistent DuckDB warehouse. All cleaning decisions are SQL and produce their own audit tables.

| Step | What it does |
|---|---|
| `sql/01_build_orders.sql` | Dedupes reviews to the **latest answer per order**, aggregates multi-item/multi-seller orders to one row, compares **dates** (not timestamps), assigns the dominant category by item price, joins zip-prefix median lat/lng and computes haversine distance. Defines `promised_days`, `actual_days`, `delay_days`, `is_late`, `low_review`. |
| `sql/02_quality_checks.sql` | Row-count **funnel**, duplicate check, impossible-date check, null counts, review-range and review-dedupe counts, malformed-line count, monthly volumes. |
| `sql/03_route_metrics.sql` | `route_metrics` on single-seller routes with ≥100 orders, plus monthly delivery aggregates. |
| `src/build_dataset.py` | Runs the SQL, filters to the analysis window, builds `orders.parquet`, exports tables, figures inputs and `kpis.csv`. |
| `src/stats_utils.py` | Wilson intervals, bootstrap CI, Cliff's delta, logistic fit, odds-ratio table, average marginal effects. |
| `notebooks/01–05` | Quality/EDA → dose-response → inference → routes/policy → repeat check. Every README number comes from these outputs. |
| `app/streamlit_app.py` | The same analysis as an interactive page: KPI cards, dose-response with intervals, route heatmap and a target-late-rate slider. |

### The funnel (every filter, counted)

| # | Step | Orders | Share of all |
|---|---|---:|---:|
| 1 | All orders in `olist_orders_dataset.csv` | 99,441 | 100.0% |
| 2 | Status = delivered | 96,478 | 97.0% |
| 3 | + delivered and estimated dates present | 96,470 | 97.0% |
| 4 | + at least one order item | 96,470 | 97.0% |
| 5 | + at least one review (latest answer kept) | 95,607 | 96.1% |
| 6 | `orders_clean` (one row per order, all months) | 95,607 | 96.1% |
| 7 | + inside 2017-01 → 2018-08 analysis window | **95,344** | **95.9%** |

Why the window: 2016 has almost no delivered orders and 2018-09 is partial, so both would distort monthly comparisons. The 263 rows removed are disclosed in the funnel, not silently dropped.

### Definitions

| Term | Definition |
|---|---|
| `promised_days` | `estimated delivery date − purchase date`, in whole days |
| `actual_days` | `delivered date − purchase date`, in whole days |
| `delay_days` | `actual_days − promised_days`; `0` means delivered on the estimated date (on time), `1` is the first late day |
| `is_late` | `delay_days > 0` (date-level, never timestamps) |
| `low_review` | `review_score ≤ 2` |
| Route | `seller_state → customer_state`, single-seller orders only, ≥100 orders |
| Distance | Haversine on **median** lat/lng per zip prefix; straight-line, so it understates road distance |

### Statistics

- **Mann–Whitney U** on review score with **Cliff's delta** and threshold labels — the rank test, not a t-test on an ordinal 1–5 scale.
- **Bootstrap** percentile interval (10,000 draws) for the low-review gap.
- **Logistic regression** with HC1 robust covariance; odds ratios with 95% CIs; **average marginal effects** and a parametric-bootstrap interval (400 draws from `N(β, cov)`).
- **Robustness**: single-item/single-seller, p1–p99 delay trim, distance dropped, plus **route fixed effects** and **seller fixed effects** (large sellers with ≥100 single-seller orders).
- **Policy simulation**: per-route `(1 − target)` quantile of actual days, rounded up, with the achieved rate recomputed — not assumed. Validated with a **temporal holdout** (quantiles fit on 2017, applied to 2018).
- **Repeat check**: Wilson interval and chi-square on first-order lateness vs any second order, restricted to first orders with ≥2 months of follow-up.

---

## Repository structure

```
delivery-promise-olist/
├── app/
│   └── streamlit_app.py
├── assets/
│   └── streamlit-app.png
├── data/
│   ├── raw/                  # downloaded CSVs (not committed)
│   └── processed/            # orders.parquet, route_metrics.csv, kpis.csv
├── notebooks/
│   ├── 01_quality_eda.ipynb
│   ├── 02_dose_response.ipynb
│   ├── 03_stats_models.ipynb
│   ├── 04_routes_policy.ipynb
│   └── 05_repeat_check.ipynb
├── reports/
│   ├── figures/
│   └── tables/
├── sql/
│   ├── 01_build_orders.sql
│   ├── 02_quality_checks.sql
│   └── 03_route_metrics.sql
├── src/
│   ├── download_data.py
│   ├── build_dataset.py
│   ├── run_notebooks.py
│   ├── stats_utils.py
│   └── viz.py
├── .streamlit/
│   └── config.toml
├── LICENSE
├── requirements.txt
└── README.md
```

## Reproduce

```bash
python -m pip install -r requirements.txt

python src/download_data.py      # ~155 MB of CSVs, once
python src/build_dataset.py      # SQL → DuckDB + parquet + tables (~4 s)
python src/run_notebooks.py      # executes notebooks 01–05 in place, writes figures/tables
python -m streamlit run app/streamlit_app.py
```

`data/processed/*.parquet` is gitignored, so run `build_dataset.py` once after cloning before starting the app.

`download_data.py` is idempotent: existing files are skipped. The notebooks resolve the project root themselves, so they run from the repository root or from `notebooks/`.

---

## What this project can't say about retention

Late deliveries are costly for satisfaction, but this dataset cannot show that they cost customers. The repeat check was run before building any retention story around the result.

- **Only 2,743 of 92,291 people (2.97%) ever place a second order** (95% Wilson interval [2.86%, 3.08%]). The marketplace is overwhelmingly one-purchase-per-person in this window.
- Among first orders with at least two months of follow-up, the repeat rate is **3.31%** after an on-time first order and **2.67%** after a late one: a **−0.64 pp** gap, chi-square **p = 0.010**, observational.
- That is statistically detectable but operationally tiny, and it cannot separate lateness from who the customer is. It is reported as **exploratory**, not as the headline.

So the cost measured here is a lost *review* on that order, not measured churn. That is the claim the data supports, and the claim the recommendations act on. A retention study needs customer-level cohorts over a longer horizon than Olist provides.

## Caveats

- **Observational, not causal.** Lateness correlates with destination, distance, month, seller and product. Controls shrink the OR from 16.3 to 15.8 — almost nothing — and route fixed effects (15.6) and seller fixed effects on large sellers (16.6) barely move it either. Still unmeasured: product quality, seller communication and stockouts, which may cause both the delay and the bad review. Seller fixed effects cover only the 197 sellers with ≥100 single-seller orders (58% of orders); the long tail of small sellers cannot carry a fixed effect.
- **Reviews are deduped to the latest answer.** 98,994 review rows cover 98,447 orders; **547 extra rows** were dropped. Five malformed CSV lines were skipped by the reader and are counted in `qc_review_rejects.csv`.
- **863 delivered orders have no review** and are excluded. They may differ systematically from reviewed orders.
- **Delivered orders only.** Cancelled and unavailable orders are out of scope, and they may be the worst customer experience of all.
- **Distance is a proxy.** Median lat/lng per zip prefix, haversine straight line; 480 rows (0.50%) have no match. Road distance and carrier network are not observed.
- **Route-level promise simulation uses the route median promise** as “current”, while the observed late rate uses each order’s own promise. Route-level medians and per-order promises can diverge, so the cap is an approximation, not a forecast.
- **In-sample counterfactual, holdout-checked in aggregate.** Required promises are computed from the same deliveries being graded. If sellers respond to a looser promise by shipping later, the gains shrink. The 2017→2018 holdout lands close to target in aggregate (10.10% at a 10% target) but misses badly on individual deteriorating routes (SP → CE at 20.4%), so route promises need periodic re-fitting, not a one-off setting.
- **No conversion, impressions or margin data.** The break-even is a sensitivity device, not an estimate of policy value. Assuming one avoided low review equals one saved order is optimistic.
- **One marketplace, 2017–2018, Brazil.** The method transfers; the coefficients and route list do not.
- **Window restriction.** 2016 and 2018-09 are excluded (263 orders), because both are too sparse/partial for fair monthly comparisons.

## Possible extensions

- Add sessions/impressions (or a small conversion experiment) to price the promise instead of computing a break-even.
- Build a proper cohort retention curve with a longer observation window, and model repeat purchase with censoring (survival analysis).
- Replace state-to-state routes with zip-prefix or micro-region routes and a road-distance matrix to sharpen the exposure map.
- Test the 10% cap as a **stepped rollout**: matched routes, pre-registered conversion and CSAT metrics, at least four weeks.
- Add carrier and warehouse cut-off data to separate “promise too short” from “carrier too slow”.
- Extend the dose-response to product categories and price tiers, where expectations may differ.

## Skills demonstrated

DuckDB SQL on ~1M geolocation rows and 99k orders · multi-table joins and aggregation to order grain · review deduplication and date-level comparison · haversine distance · funnel auditing and data-quality disclosure · Mann–Whitney with Cliff's delta · bootstrap intervals · controlled logistic regression with odds ratios and average marginal effects · robustness checks · route segmentation and quantile-based policy simulation · route and seller fixed-effects models · temporal holdout validation of a policy simulation · break-even/sensitivity framing · Streamlit app · honest limitation writing
