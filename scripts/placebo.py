"""Smoother gap on series with no regimes, against the real market and a regime control.

    uv run python scripts/placebo.py            # writes results/placebo*.csv/.md and a figure
    uv run python scripts/placebo.py --fast     # a few replicates, into results_fast/

Uses the market file already downloaded by scripts/fetch_data.py and makes no
network requests. One process. Seeds are fixed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hindsight import experiments as ex
from hindsight import placebo
from hindsight.data import load_french_daily
from reproduce import write_table

ROOT = Path(__file__).resolve().parents[1]
FULL_REPS = {"iid_resample": 200, "iid_normal": 20, "hmm": 100}
FAST_REPS = {"iid_resample": 4, "iid_normal": 2, "hmm": 2}


def figure(table: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {
        "iid_resample": "real days, drawn i.i.d.",
        "iid_normal": "i.i.d. Normal",
        "hmm": "simulated from the fitted\ntwo-state model",
    }
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, kind in enumerate(placebo.KINDS):
        v = table.loc[table["kind"] == kind, "gap_smoother"].dropna().to_numpy()
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, v.size)
        ax.scatter(v, i + jitter, s=8, alpha=0.5)
    real = float(table.loc[table["kind"] == "real", "gap_smoother"].iloc[0])
    ax.axvline(real, color="black", lw=1)
    ax.text(real, len(placebo.KINDS) - 0.4, f" real market {real:.2f}", va="center")
    ax.axvline(0, color="grey", lw=0.6, ls="--")
    ax.set_yticks(range(len(placebo.KINDS)), [names[k] for k in placebo.KINDS])
    ax.set_xlabel("Sharpe ratio, smoothed labels minus filtered labels")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out: Path = args.out_dir or (ROOT / ("results_fast" if args.fast else "results"))
    out.mkdir(parents=True, exist_ok=True)

    returns = load_french_daily(args.data_dir)
    y = returns["mkt_rf"].to_numpy(dtype=np.float64)
    config = ex.FULL
    ends = ex.refit_dates(pd.DatetimeIndex(returns.index), config.burn_in_years, config.refit)
    first = int(ends[0]) + 1
    started = time.perf_counter()
    table = placebo.run(
        y, first, FAST_REPS if args.fast else FULL_REPS, config.seed, config.max_iter, log=True
    )
    write_table(table, out / "placebo")
    write_table(placebo.summary(table), out / "placebo_summary")
    figure(table, out / "placebo.png")
    print(
        f"done in {time.perf_counter() - started:.0f} s, {len(table)} rows, scored from day {first}"
    )


if __name__ == "__main__":
    main()
