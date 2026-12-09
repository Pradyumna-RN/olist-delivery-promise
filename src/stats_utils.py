"""
stats_utils.py — the statistics the notebooks share.

Everything here is deliberately small and explicit: the point of the project is
to be able to explain each line. Formulas are stated in the docstrings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from statsmodels.stats.proportion import proportion_confint


# ---------------------------------------------------------------- proportions
def wilson_interval(k: int | float, n: int | float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a proportion. Returns (low, high)."""
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def rate_with_ci(k: int | float, n: int | float) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"n": int(n), "k": int(k), "rate": k / n, "ci_low": lo, "ci_high": hi}


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CI for mean(a) - mean(b) (independent samples).

    Resamples orders with replacement, so it makes no normality assumption.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "diff": float(a.mean() - b.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": n_boot,
    }


# ------------------------------------------------------------------- effect size
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta = P(a > b) - P(a < b), computed from the Mann-Whitney U.

    U from scipy counts pairs where a > b (plus half the ties). With n_a * n_b
    pairs, delta = 2U / (n_a n_b) - 1. Range [-1, 1]; 0 means the two groups
    overlap completely. This is the same quantity reported as the rank-biserial
    correlation, so we use one number and one name throughout.
    """
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def delta_magnitude(delta: float) -> str:
    """Romano et al. (2006) thresholds, used only as a plain-language label."""
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.330:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def mann_whitney_report(late: np.ndarray, ontime: np.ndarray) -> dict:
    res = stats.mannwhitneyu(late, ontime, alternative="two-sided")
    d = cliffs_delta(late, ontime)
    return {
        "n_late": int(len(late)),
        "n_ontime": int(len(ontime)),
        "median_late": float(np.median(late)),
        "median_ontime": float(np.median(ontime)),
        "mean_late": float(np.mean(late)),
        "mean_ontime": float(np.mean(ontime)),
        "u_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "cliffs_delta": d,
        "magnitude": delta_magnitude(d),
    }


# ------------------------------------------------------------------ regression
def fit_logit(formula: str, data: pd.DataFrame):
    """Binomial logit via statsmodels' formula API, quiet output."""
    import statsmodels.formula.api as smf

    return smf.logit(formula, data=data).fit(disp=0)


def odds_ratio_table(res, alpha: float = 0.05) -> pd.DataFrame:
    """Odds ratios with Wald CIs, sorted by |log OR| so the big terms come first."""
    ci = res.conf_int(alpha=alpha)
    out = pd.DataFrame(
        {
            "term": res.params.index,
            "coef": res.params.to_numpy(),
            "odds_ratio": np.exp(res.params.to_numpy()),
            "or_ci_low": np.exp(ci[0].to_numpy()),
            "or_ci_high": np.exp(ci[1].to_numpy()),
            "p_value": res.pvalues.to_numpy(),
        }
    )
    out["abs_log_or"] = out["coef"].abs()
    return out.sort_values("abs_log_or", ascending=False).drop(columns="abs_log_or")


def average_marginal_effect(
    res,
    term: str = "is_late",
    values: tuple[float, float] = (0.0, 1.0),
    n_sims: int = 500,
    seed: int = 7,
    alpha: float = 0.05,
) -> dict:
    """Average marginal effect of a 0/1 term, with a parametric bootstrap CI.

    AME = mean over orders of [P(low review | term=1) - P(low review | term=0)].
    The interval draws coefficients from N(beta_hat, cov(beta_hat)), refits the
    probability for every order and takes the percentile interval. Same data,
    uncertainty from the model only — see the README caveats.
    """
    X = res.model.exog
    j = res.model.exog_names.index(term)
    beta = np.asarray(res.params)
    cov = np.asarray(res.cov_params())

    X0 = X.copy()
    X0[:, j] = values[0]
    X1 = X.copy()
    X1[:, j] = values[1]

    point = float(np.mean(expit(X1 @ beta) - expit(X0 @ beta)))
    rng = np.random.default_rng(seed)
    sims = np.empty(n_sims)
    for s in range(n_sims):
        b = rng.multivariate_normal(beta, cov)
        sims[s] = np.mean(expit(X1 @ b) - expit(X0 @ b))
    lo, hi = np.percentile(sims, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "term": term,
        "ame": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_sims": n_sims,
    }


# ------------------------------------------------------------------ helpers
def load_orders(root) -> pd.DataFrame:
    """Load the analysis parquet built by src/build_dataset.py."""
    import pathlib

    path = pathlib.Path(root) / "data" / "processed" / "orders.parquet"
    df = pd.read_parquet(path)
    df["delay_bucket"] = pd.Categorical(
        df["delay_bucket"],
        categories=[
            "early 4+d",
            "early 0-3d or on time",
            "late 1-3d",
            "late 4-7d",
            "late 8d+",
        ],
        ordered=True,
    )
    return df
