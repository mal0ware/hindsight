"""The placebo: no regimes should mean no smoother gap; real regimes should give one."""

from __future__ import annotations

import numpy as np

from hindsight import placebo
from hindsight.model import GaussianMS, simulate


def _regimes() -> GaussianMS:
    return GaussianMS(
        mu=np.array([0.0006, -0.0010]),
        sigma=np.array([0.007, 0.022]),
        P=np.array([[0.985, 0.015], [0.045, 0.955]]),
        initial=np.array([0.75, 0.25]),
    )


def test_gap_is_near_zero_on_iid_draws_from_a_fat_tailed_series() -> None:
    rng = np.random.default_rng(0)
    y, _ = simulate(_regimes(), 6000, rng)
    gaps = []
    for rep in range(6):
        sample = placebo.draw("iid_resample", y, _regimes(), np.random.default_rng(rep))
        res = placebo.smoother_gap(sample, 500, max_iter=5000)
        assert res.converged
        gaps.append(res.gap)
    assert abs(float(np.mean(gaps))) < 0.1


def test_gap_is_large_with_real_regimes() -> None:
    gaps = []
    for rep in range(3):
        y, _ = simulate(_regimes(), 6000, np.random.default_rng(100 + rep))
        gaps.append(placebo.smoother_gap(y, 500, max_iter=5000).gap)
    assert min(gaps) > 0.2


def test_summary_skips_replicates_that_never_hold_the_market() -> None:
    import pandas as pd

    table = pd.DataFrame(
        {
            "kind": ["a", "a", "a"],
            "gap_smoother": [0.1, np.nan, -0.1],
            "gap_smoother_one_day_later": [0.0, np.nan, 0.0],
            "sharpe_smoothed": [0.5, np.nan, 0.4],
            "sharpe_filtered": [0.4, np.nan, 0.5],
            "sharpe_buy_and_hold": [0.4, 0.3, 0.4],
            "p_stay_turbulent": [0.2, 0.9, 0.2],
            "em_converged": [True, True, True],
        }
    )
    row = placebo.summary(table).iloc[0]
    assert row["replicates"] == 3
    assert row["replicates_never_in_market"] == 1
    assert abs(row["gap_smoother_mean"]) < 1e-12
    assert row["gap_smoother_share_above_zero"] == 0.5


def test_persistent_nulls_remove_one_difference_between_states() -> None:
    y, _ = simulate(_regimes(), 20000, np.random.default_rng(5))
    same_mean = placebo.draw("hmm_equal_mean", y, _regimes(), np.random.default_rng(6))
    same_vol = placebo.draw("hmm_equal_vol", y, _regimes(), np.random.default_rng(7))
    # equal volatility: no fat tails left, kurtosis near the Normal value of 3
    z = (same_vol - same_vol.mean()) / same_vol.std()
    assert abs(float(np.mean(z**4)) - 3.0) < 0.2
    # equal means: volatility still clusters, so squared returns stay autocorrelated
    sq = same_mean**2 - np.mean(same_mean**2)
    assert float(np.mean(sq[1:] * sq[:-1]) / np.mean(sq * sq)) > 0.1
    # the fit on it finds the persistent volatility state
    res = placebo.smoother_gap(same_mean, 500, max_iter=5000)
    assert res.p_stay_turbulent > 0.8
