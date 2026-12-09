# Methodology

Companion to the [README](../README.md): the funnel, definitions, statistics, retention check and full caveats. Every number below comes from notebooks 01–05 and the tables in `reports/tables/`.

## Data and build

Source: the public **Olist Brazilian E-Commerce** dataset (official `olist/work-at-olist-data` GitHub mirror; no Kaggle credentials needed). The nine CSVs land in `data/raw/` (gitignored) via `src/download_data.py`, then load into a persistent DuckDB warehouse. All cleaning decisions are SQL and produce their own audit tables.

| Step | What it does |
|---|---|
| `sql/01_build_orders.sql` | Dedupes reviews to the **latest answer per order**, aggregates multi-item/multi-seller orders to one row, compares **dates** (not timestamps), assigns the dominant category by item price, joins zip-prefix median lat/lng and computes haversine distance. Defines `promised_days`, `actual_days`, `delay_days`, `is_late`, `low_review`. |
| `sql/02_quality_checks.sql` | Row-count **funnel**, duplicate check, impossible-date check, null counts, review-range and review-dedupe counts, malformed-line count, monthly volumes. |
| `sql/03_route_metrics.sql` | `route_metrics` on single-seller routes with ≥100 orders, plus monthly delivery aggregates. |
| `src/build_dataset.py` | Runs the SQL, filters to the analysis window, builds `orders.parquet` (gitignored; rebuilt on clone), exports tables and `kpis.csv`. |
| `src/stats_utils.py` | Wilson intervals, bootstrap CI, Cliff's delta, logistic fit, odds-ratio table, average marginal effects. |
| `notebooks/01–05` | Quality/EDA → dose-response → inference → routes/policy → repeat check. |
| `app/streamlit_app.py` | Interactive page: KPI cards, dose-response with intervals, route heatmap and a target-late-rate slider. |

## The funnel (every filter, counted)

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

## Definitions

| Term | Definition |
|---|---|
| `promised_days` | `estimated delivery date − purchase date`, in whole days |
| `actual_days` | `delivered date − purchase date`, in whole days |
| `delay_days` | `actual_days − promised_days`; `0` means delivered on the estimated date (on time), `1` is the first late day |
| `is_late` | `delay_days > 0` (date-level, never timestamps) |
| `low_review` | `review_score ≤ 2` |
| Route | `seller_state → customer_state`, single-seller orders only, ≥100 orders |
| Distance | Haversine on **median** lat/lng per zip prefix; straight-line, so it understates road distance |

Two labelling clarifications that matter when quoting the dose-response:

- **11.5% is the near-boundary bucket** (early 0–3 days or delivered exactly on the estimated date), not all on-time orders. Pooled on-time is **9.25%**, because 83,016 of the 88,983 on-time orders arrived 4+ days early at a 9.1% low-review rate.
- **The 8+-day tail drives the binary effect:** it is 43.6% of late orders but contributes 55.3% of late low reviews (18.0% of all low reviews), while late 1–3 days — 29.1% of late orders — contributes only 15.0% of late low reviews. The median late order is 7 days late (mean 10.5).

![Dose-response](../reports/figures/02_dose_response.png)

## Statistics

- **Mann–Whitney U** on review score with **Cliff's delta −0.64** (large) — the rank test, not a t-test on an ordinal 1–5 scale. 53.8% of late orders get one star versus 6.6% of on-time orders.
- **Bootstrap** percentile interval (10,000 draws) for the low-review gap: **53.1 pp [52.0, 54.3]** (62.4% late vs 9.25% on time).
- **Logistic regression** with HC1 robust covariance; odds ratios with 95% CIs; **average marginal effects** and a parametric-bootstrap interval (400 draws from `N(β, cov)`). Uncontrolled OR **16.28 [15.40, 17.22]**; controlled for distance, log freight, log price, weight, same-state, category group and purchase month, OR **15.75 [14.85, 16.71]**, pseudo-R² 0.149, AME **50.9 pp [49.7, 52.1]**.
- **Robustness:** single-item/single-seller OR 19.0; delays trimmed to p1–p99 OR 14.3; distance dropped (keeping the 480 geolocation-missing orders) OR 15.5.
- **Route fixed effects** (68 routes with ≥100 single-seller orders, 88,397 orders): OR **15.57 [14.64, 16.57]**, AME 49.7 pp.
- **Seller fixed effects** (197 sellers with ≥100 single-seller orders, 55,387 orders — 58% of volume): OR **16.59 [15.32, 17.96]**, AME 50.0 pp. Within the same route, and within the same large seller, a late order is still roughly sixteen times as likely to draw a 1–2 star review.
- **Policy simulation:** for a target late rate `T`, the required promise on a route is the `(1 − T)` quantile of that route's actual delivery days, rounded up, with the achieved rate recomputed — not assumed. Two modes: **cap** (pad only routes that miss the target) and **uniform reset** (every route gets exactly its target quantile promise; a diagnostic for misallocation). Headline: a 10% cap changes 14 routes, adds **+0.76 promised days** network-wide, moves the late rate 6.70% → 5.88% and avoids ~41 low reviews per 10,000 orders; a 5% cap costs +3.22 days for ~117 per 10,000. Break-even conversion loss is **0.55% per extra promised day** at the 10% cap (0.36% at 5%).
- **Temporal holdout:** required promises fitted on **2017** deliveries only (routes with ≥100 fit orders and ≥30 test orders: 48 routes, 47,277 test orders) applied to **2018** land at **10.10%** achieved for a 10% target and **5.31%** for 5% in aggregate — but miss badly on deteriorating routes (SP → CE: 29-day fitted promise, **20.4%** late in 2018). Aggregate calibration transfers; route promises must be re-fit and monitored regularly.

![Route heatmap](../reports/figures/04_route_heatmap.png)

## Retention check

Late deliveries are costly for satisfaction, but this dataset cannot show that they cost customers. The repeat check was run before building any retention story around the result (notebook 05):

- **Only 2,743 of 92,291 people (2.97%) ever place a second order** (95% Wilson interval [2.86%, 3.08%]). The marketplace is overwhelmingly one-purchase-per-person in this window.
- Among first orders with at least two months of follow-up, the repeat rate is **3.31%** after an on-time first order and **2.67%** after a late one: a **−0.64 pp** gap, chi-square **p = 0.010**, observational.
- That is statistically detectable but operationally tiny, and it cannot separate lateness from who the customer is. It is reported as **exploratory**, not as the headline.

So the cost measured here is a lost *review* on that order, not measured churn. A retention study needs customer-level cohorts over a longer horizon than Olist provides.

## Caveats

- **Observational, not causal.** Lateness correlates with destination, distance, month, seller and product. Controls shrink the OR from 16.3 to 15.8 — almost nothing — and route fixed effects (15.6) and seller fixed effects on large sellers (16.6) barely move it either. Still unmeasured: product quality, seller communication and stockouts, which may cause both the delay and the bad review. Seller fixed effects cover only the 197 sellers with ≥100 single-seller orders (58% of orders); the long tail of small sellers cannot carry a fixed effect.
- **Reviews are deduped to the latest answer.** 98,994 review rows cover 98,447 orders; **547 extra rows** were dropped. Five malformed CSV lines were skipped by the reader and are counted in `qc_review_rejects.csv`.
- **863 delivered orders have no review** and are excluded. They may differ systematically from reviewed orders.
- **Delivered orders only.** Cancelled and unavailable orders are out of scope, and they may be the worst customer experience of all.
- **Distance is a proxy.** Median lat/lng per zip prefix, haversine straight line; 480 rows (0.50%) have no match. Road distance and carrier network are not observed.
- **Route-level promise simulation uses the route median promise** as “current”, while the observed late rate uses each order's own promise. Route-level medians and per-order promises can diverge, so the cap is an approximation, not a forecast.
- **In-sample counterfactual, holdout-checked in aggregate.** Required promises are computed from the same deliveries being graded. If sellers respond to a looser promise by shipping later, the gains shrink. The 2017→2018 holdout lands close to target in aggregate (10.10% at a 10% target) but misses badly on individual deteriorating routes (SP → CE at 20.4%), so route promises need periodic re-fitting, not a one-off setting.
- **No conversion, impressions or margin data.** The break-even is a sensitivity device, not an estimate of policy value. Assuming one avoided low review equals one saved order is optimistic.
- **One marketplace, 2017–2018, Brazil.** The method transfers; the coefficients and route list do not.
- **Window restriction.** 2016 and 2018-09 are excluded (263 orders), because both are too sparse/partial for fair monthly comparisons.

## Possible extensions

- Add sessions/impressions (or a small conversion experiment) to price the promise instead of computing a break-even.
- Build a proper cohort retention curve with a longer observation horizon, and model repeat purchase with censoring (survival analysis).
- Replace state-to-state routes with zip-prefix or micro-region routes and a road-distance matrix to sharpen the exposure map.
- Test the 10% cap as a **stepped rollout**: matched routes, pre-registered conversion and CSAT metrics, at least four weeks.
- Add carrier and warehouse cut-off data to separate “promise too short” from “carrier too slow”.
- Extend the dose-response to product categories and price tiers, where expectations may differ.
