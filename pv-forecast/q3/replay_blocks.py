"""Replay the 12-per-station sampling scheme on public data only.

Anchor the primary experiment at the last available day, then shift the
entire calendar back by 1..7 days as a sensitivity analysis. Different
shifts overlap and must not be counted as independent validation samples.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import analog
import baseline
import run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_results"
PER_SITE, POINTS, DAYS = 12, 96, 8
SIZE = PER_SITE * DAYS
FORECAST = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
METHODS = ["yesterday", "ridge", "analog", "final"]


def replay(data, start, shift, fold):
    end = start + pd.Timedelta(days=SIZE)
    training = data[data.time < start].copy()
    window = data[(data.time >= start) & (data.time < end)]
    assert training.time.max() < start and len(window) == 3 * SIZE * POINTS
    ridge, similar = baseline.fit(training.copy()), analog.fit(training.copy())
    cases, labels = [], {}
    for site, group in window.groupby("site"):
        expected = pd.date_range(start, periods=SIZE * POINTS, freq="15min")
        assert group.time.reset_index(drop=True).equals(pd.Series(expected))
        for i in range(PER_SITE):
            lo, hi = i * DAYS * POINTS, (i+1) * DAYS * POINTS
            h = group.iloc[lo:hi-POINTS].copy()
            target = group.iloc[hi-POINTS:hi]
            f = target[FORECAST].copy()
            assert len(h) == 672 and h.time.max() < f.time.min() and len(f) == 96
            cid = f"{site}{i+1:02d}"
            cases.append((cid, h, f))
            labels[cid] = target.power_mw.to_numpy(copy=True)
    # The original course driver fits once per window and sees only h and f.
    actual = run.replay(training, cases)
    assert len(cases) == 36 and len(actual) == 3456
    rows = []
    for cid, h, f in cases:
        result = actual[actual.case_id == cid]
        assert np.array_equal(result.time.to_numpy(), f.time.to_numpy())
        capacity = f.capacity_mw.to_numpy()
        predictions = {
            "yesterday": h.power_mw.to_numpy()[-POINTS:],
            "ridge": baseline.predict(ridge, h, f),
            "analog": analog.predict(similar, h, f),
            "final": result.prediction_mw.to_numpy(),
        }
        assert ((predictions["final"] >= 0) & (predictions["final"] <= capacity)).all()
        scores = {}
        for key, prediction in predictions.items():
            assert prediction.shape == (POINTS,) and np.isfinite(prediction).all()
            scores[key] = 100 * np.mean(np.abs(prediction-labels[cid]) / capacity)
        rows.append(dict(shift=shift, fold=fold, trained_through=training.time.max().date(),
                         site=f.site.iat[0], date=f.time.iat[0].date(), **scores))
    return rows


def main():
    data = run.load(ROOT / "train.csv").sort_values(["site", "time"])
    stop = data.time.max().normalize() + pd.Timedelta(days=1)
    rows = []
    for shift in range(DAYS):
        for fold in (1, 2, 3):
            start = stop - pd.Timedelta(days=shift + (4-fold) * SIZE)
            rows.extend(replay(data, start, shift, fold))
    cases = pd.DataFrame(rows)
    assert (cases.groupby(["shift", "fold", "site"]).size() == PER_SITE).all()
    assert not cases.duplicated(["shift", "site", "date"]).any()
    # Each station has 12 days of 96 samples with fixed capacity.
    by_site = cases.groupby(["shift", "fold", "site"])[METHODS].mean()
    table = by_site.groupby(["shift", "fold"]).mean().reset_index()
    for ref in ("ridge", "analog"):
        table["gain_vs_" + ref + "_pp"] = table[ref] - table.final
    bounds = cases.groupby(["shift", "fold"]).agg(
        trained_through=("trained_through", "first"), first=("date", "min"), last=("date", "max"))
    table = bounds.reset_index().merge(table, validate="one_to_one", on=["shift", "fold"])
    OUT.mkdir(exist_ok=True)
    cases.to_csv(OUT / "block_cases.csv", index=False)
    table.to_csv(OUT / "block_scores.csv", index=False)
    print("Primary schedule (public data, nMAE in percent):")
    print(table[table["shift"] == 0].round(5).to_string(index=False))
    for ref in ("ridge", "analog"):
        print(f"Lower error than {ref} by starting position (overlapping schedules):")
        print((table.final < table[ref]).groupby(table.fold).sum().to_dict())


if __name__ == "__main__":
    main()
