# Delivery Promise Optimization: Olist E-Commerce

> **How should a marketplace set its delivery promise, and what do late deliveries actually cost in satisfaction?**

**🔗 [Live interactive app](https://delivery-promise-optimization-olist-e-commerce-epc3zbxvtpzumin.streamlit.app/)** · **📄 [Methodology](docs/METHODOLOGY.md)** · **📓 [Policy notebook](notebooks/04_routes_policy.ipynb)**

> **Short on time?** 30 seconds: read this page. 5 minutes: open the live app and its policy simulator. Full detail: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) and the five notebooks in [`notebooks/`](notebooks/) (outputs already saved, no need to run anything).

**Result in three lines:** late deliveries draw 1–2 star reviews **62%** of the time versus **9%** on time (odds ratio 15.8, unchanged under route and seller fixed effects). The damage is a cliff in the first week late, not a gradient. Capping the worst routes at a 10% late rate costs only **+0.76 promised days** network-wide; blanket padding is not supported by this data.

[![Streamlit app](assets/streamlit-app.png)](assets/streamlit-app.png)

![Policy simulator](assets/streamlit-policy.png)

**Data:** public [Olist Brazilian E-Commerce dataset](https://github.com/olist/work-at-olist-data), 99,441 orders (2016–2018). **Analysed:** 95,344 delivered orders · 6.7% late · 69 routes with ≥100 orders.
**Stack:** DuckDB SQL → Python (pandas, statsmodels) → Jupyter → Streamlit

---

## Key findings

1. **Lateness is a cliff, not a gradient.** 1–2 star rate: 9.1% when early by 4+ days, 32% when 1–3 days late, 68% when 4–7 days late, 79% beyond a week.
2. **The effect survives controls.** Controlled odds ratio 15.8 [14.9, 16.7]; route fixed effects 15.6; seller fixed effects 16.6. Distance, price, freight, category and month don't explain it away.
3. **6.7% of orders produce 32.5% of all 1–2 star reviews.** A small operational failure, a large reputational one.
4. **The promise is padded overall but misallocated.** Median promise is 24 days against a 10-day median delivery, yet 11 routes are under-promised (11.6% late). The biggest is **SP → RJ**: 7,925 orders, 14.1% late.
5. **Cap the worst routes; don't pad everything.** A 10% route-level late target changes 14 routes, adds 0.76 promised days and avoids ~41 low reviews per 10,000 orders. A 5% target costs 3.22 days for ~117.

![Dose-response](reports/figures/02_dose_response.png)

| Delivery vs promise | Orders | 1–2 star rate |
|---|---|---|
| Early by 4+ days | 83,016 | 9.1% |
| Early 0–3 days / on time | 5,967 | 11.5% |
| Late 1–3 days | 1,848 | 32.2% |
| Late 4–7 days | 1,742 | 67.6% |
| Late 8+ days | 2,771 | 79.3% |

---

## Recommendations

| # | Action | Evidence |
|---|---|---|
| 1 | **Fix SP → RJ first**: audit carrier, hub and seller cut-off times | 51% of the 10%-cap gain comes from this one route |
| 2 | **Set a 10% route-level late target**, padding only routes that miss it | 6.70% → 5.88% late for +0.76 days |
| 3 | **Don't blanket-pad**: the median promise already exceeds actual delivery by 14 days | Shortening is a conversion bet; A/B test it |
| 4 | **Measure conversion before changing any promise** | Break-even is only ~0.55% conversion loss per extra day |

---

## Limitations (read before quoting numbers)

- **Observational, not causal.** Product quality, seller communication and stockouts are unmeasured.
- **Why not a predictive model?** The decision here is a transparent per-route promise rule (a target quantile of actual delivery times), and an explainable rule that operations can audit and adjust beats a black-box forecast of lateness or reviews.
- **Reviews, not retention.** Only 3.0% of customers order twice, so this measures lost reviews, not lost customers.
- **In-sample policy simulation.** A 2017→2018 holdout hits the target in aggregate (10.10% for a 10% target) but misses on individual routes (SP → CE ran 20.4% late), so promises need regular re-fitting.
- **No conversion or margin data**, so the break-even is a sensitivity check, not a value estimate.
- **One Brazilian marketplace, 2017–2018.** The method transfers; the coefficients and routes don't.

---

## Repository

```
├── app/streamlit_app.py     # interactive dashboard
├── assets/                  # README screenshots
├── data/processed/          # orders.parquet + small CSVs (raw CSVs gitignored)
├── sql/                     # order build, quality checks, route metrics
├── src/                     # data build + stats utilities
├── notebooks/01–05          # EDA → dose-response → models → routes/policy → repeat check
├── reports/                 # figures and tables
├── docs/METHODOLOGY.md      # funnel, definitions, statistics, full caveats
├── .streamlit/config.toml   # theme + minimal toolbar
├── LICENSE
└── requirements.txt
```

## Skills shown

DuckDB SQL · data-quality auditing · odds ratios & marginal effects · bootstrap intervals · fixed-effects robustness · policy simulation with temporal holdout · Streamlit · honest limitation writing

---

## Run it

```bash
pip install -r requirements.txt
python src/download_data.py     # ~155 MB, once
python src/build_dataset.py     # SQL → DuckDB + parquet
python src/run_notebooks.py     # runs notebooks 01–05
python -m streamlit run app/streamlit_app.py
```

**Deploy (Streamlit Cloud):** set the main file path to `app/streamlit_app.py`. `data/processed/orders.parquet` is committed to the repo, so the app loads its data directly — no download or build step runs on the server.
