"""Placebo: the smoother gap on returns that have no regimes.

On i.i.d. returns there is nothing for a regime model to find, so any Sharpe
ratio the smoothed labels gain over the filtered ones (both with the same
full-sample parameters) can only come from the smoother reading the days it
trades on. Three kinds of series are drawn, all as long as the real one:

* ``iid_resample``: days of the real market drawn with replacement. Fat tails
  are kept; volatility clustering and every other dependence are destroyed.
* ``iid_normal``: Normal draws with the real market's mean and standard deviation.
* ``hmm``: paths simulated from the two-state model fitted to the real market,
  as a positive control that does have regimes.

Two more were added after review, because the fitted model on ``iid_resample``
does not persist, so its smoothed and filtered labels agree by construction.
Both keep persistent states and remove one way of exploiting them:

* ``hmm_equal_mean``: the fitted model with both means set to the market's mean.
  Volatility regimes persist; the expected return is the same in both states.
* ``hmm_equal_vol``: the fitted model with both volatilities set to the market's
  standard deviation. Only the (small) difference in means is left.

Only the full-sample fit is needed for the smoother gap, so the past-only
refits of the main experiment are not run here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hindsight.model import GaussianMS, fit_em, infer, simulate
from hindsight.strategy import positions, sharpe_ratio, strategy_returns

FloatArray = NDArray[np.float64]

KINDS = ("iid_resample", "iid_normal", "hmm")
#: persistent states with no exploitable difference in one moment (added after review)
PERSISTENT_KINDS = ("hmm_equal_mean", "hmm_equal_vol")
ALL_KINDS = KINDS + PERSISTENT_KINDS


@dataclass(frozen=True)
class GapResult:
    smoothed: float
    filtered: float
    buy_and_hold: float
    smoothed_later: float
    filtered_later: float
    time_in_market_smoothed: float
    p_stay_calm: float
    p_stay_turbulent: float
    sigma_ratio: float
    n_iter: int
    converged: bool

    @property
    def gap(self) -> float:
        return self.smoothed - self.filtered

    @property
    def gap_later(self) -> float:
        return self.smoothed_later - self.filtered_later


def smoother_gap(y: FloatArray, first: int, max_iter: int = 20000) -> GapResult:
    """Fit two states on all of ``y`` and score both label sets from day ``first``."""
    fit = fit_em(y, k=2, max_iter=max_iter)
    inference = infer(y, fit.params)
    calm_s = inference.smoothed[:, 0] > 0.5
    calm_f = inference.filtered[:, 0] > 0.5

    def sharpe(calm: NDArray[np.bool_], delay: int) -> float:
        return sharpe_ratio(strategy_returns(y, positions(calm, delay))[first:])

    p = fit.params
    return GapResult(
        smoothed=sharpe(calm_s, 0),
        filtered=sharpe(calm_f, 0),
        buy_and_hold=sharpe_ratio(y[first:]),
        smoothed_later=sharpe(calm_s, 1),
        filtered_later=sharpe(calm_f, 1),
        time_in_market_smoothed=float(np.mean(calm_s[first - 1 : -1])),
        p_stay_calm=float(p.P[0, 0]),
        p_stay_turbulent=float(p.P[1, 1]),
        sigma_ratio=float(p.sigma[1] / p.sigma[0]),
        n_iter=fit.n_iter,
        converged=fit.converged,
    )


def draw(kind: str, y: FloatArray, fitted: GaussianMS, rng: np.random.Generator) -> FloatArray:
    """One placebo (or control) series as long as ``y``."""
    n = y.shape[0]
    if kind == "iid_resample":
        return np.asarray(y[rng.integers(0, n, n)], dtype=np.float64)
    if kind == "iid_normal":
        return np.asarray(rng.normal(float(y.mean()), float(y.std(ddof=1)), n), dtype=np.float64)
    if kind == "hmm":
        out, _ = simulate(fitted, n, rng)
        return np.asarray(out, dtype=np.float64)
    if kind == "hmm_equal_mean":
        same = replace(fitted, mu=np.full(fitted.k, float(y.mean())))
        out, _ = simulate(same, n, rng)
        return np.asarray(out, dtype=np.float64)
    if kind == "hmm_equal_vol":
        same = replace(fitted, sigma=np.full(fitted.k, float(y.std(ddof=1))))
        out, _ = simulate(same, n, rng)
        return np.asarray(out, dtype=np.float64)
    raise ValueError(f"unknown kind {kind!r}")


def run(
    y: FloatArray,
    first: int,
    reps: dict[str, int],
    seed: int,
    max_iter: int = 20000,
    log: bool = False,
) -> pd.DataFrame:
    """One row per replicate, plus a row for the real series (kind ``real``)."""
    real = smoother_gap(y, first, max_iter)
    fitted = fit_em(y, k=2, max_iter=max_iter).params
    rows = [{"kind": "real", "rep": 0, **_row(real)}]
    for kind in ALL_KINDS:
        if kind not in reps:
            continue
        for rep in range(reps[kind]):
            rng = np.random.default_rng([seed, ALL_KINDS.index(kind), rep])
            res = smoother_gap(draw(kind, y, fitted, rng), first, max_iter)
            rows.append({"kind": kind, "rep": rep, **_row(res)})
        if log:
            print(f"  {kind}: {reps.get(kind, 0)} replicates done", flush=True)
    return pd.DataFrame(rows)


def _row(r: GapResult) -> dict[str, float | int | bool]:
    return {
        "sharpe_smoothed": r.smoothed,
        "sharpe_filtered": r.filtered,
        "sharpe_buy_and_hold": r.buy_and_hold,
        "gap_smoother": r.gap,
        "gap_smoother_one_day_later": r.gap_later,
        "time_in_market_smoothed": r.time_in_market_smoothed,
        "p_stay_calm": r.p_stay_calm,
        "p_stay_turbulent": r.p_stay_turbulent,
        "sigma_ratio": r.sigma_ratio,
        "em_iterations": r.n_iter,
        "em_converged": r.converged,
    }


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard error, spread and share above zero of the gap, by kind.

    A replicate whose labels never hold the market has no Sharpe ratio and no gap;
    those are counted in ``replicates_never_in_market`` and left out of the rest.
    """
    rows = []
    for kind, all_part in table.groupby("kind", sort=False):
        part = all_part[np.isfinite(all_part["gap_smoother"].to_numpy(dtype=np.float64))]
        row: dict[str, object] = {
            "kind": kind,
            "replicates": len(all_part),
            "replicates_never_in_market": len(all_part) - len(part),
        }
        if part.empty:
            rows.append(row)
            continue
        for col in ("gap_smoother", "gap_smoother_one_day_later"):
            v = part[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(v.mean())
            row[f"{col}_se"] = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan
            row[f"{col}_p05"] = float(np.quantile(v, 0.05))
            row[f"{col}_p95"] = float(np.quantile(v, 0.95))
            row[f"{col}_share_above_zero"] = float(np.mean(v > 0))
        row["sharpe_smoothed_mean"] = float(part["sharpe_smoothed"].mean())
        row["sharpe_filtered_mean"] = float(part["sharpe_filtered"].mean())
        row["sharpe_buy_and_hold_mean"] = float(part["sharpe_buy_and_hold"].mean())
        row["p_stay_turbulent_median"] = float(part["p_stay_turbulent"].median())
        row["em_not_converged"] = int((~all_part["em_converged"].astype(bool)).sum())
        rows.append(row)
    return pd.DataFrame(rows)
