"""Sensitivity of the submitted model to changes in forecast representation.

Inputs only are changed. No labels enter either predictor. Each worker fits
the same training prefix once and holds the result fixed for its test cases.
"""
from pathlib import Path
import hashlib
import sys
import pandas as pd
import numpy as np
import solution
import three_state_ref as reference

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'robust_results'
CHANGES = ('original', 'temperature_1dp', 'temperature_2dp', 'temperature_3dp',
           'amplitude_plus', 'amplitude_minus', 'ghi_1dp', 'phase', 'jitter', 'mixed')
FOLDS = [(93, 93, 173), (173, 173, 253), (253, 253, 365), (333, 334, 365)]


def change(raw, name):
    d = raw.copy()
    t = d.nwp_temp.to_numpy().copy()
    j = np.arange(len(t)) % 96
    angle = np.pi * (j - 32) / 48
    if name in ('amplitude_plus', 'mixed'):
        t += .1 * np.sin(angle)
    if name == 'amplitude_minus':
        t -= .1 * np.sin(angle)
    if name == 'phase':
        t += 5 * (np.sin(angle + np.pi / 96) - np.sin(angle))
    if name == 'jitter':
        t += np.random.default_rng(1703).normal(0, .02, len(t))
    if name.startswith('temperature_'):
        t = t.round(int(name[-3]))
    if name == 'mixed':
        t = t.round(1)
    if name == 'ghi_1dp':
        d['nwp_ghi'] = d.nwp_ghi.round(1)
    d['nwp_temp'] = t
    return d


def replay(job):
    start, begin, end, names = job
    raw = pd.read_csv(ROOT/'train.csv', parse_dates=['time'])
    training = raw[raw.time < raw.time.min() + pd.Timedelta(days=start)]
    new = solution.fit(training.copy())
    old = reference.fit(training.copy())
    records = []
    for name in names:
        for site, g in change(raw, name).groupby('site'):
            for day in range(begin, end):
                k = 96 * day
                hist = g.iloc[k-672:k]
                forecast = g.iloc[k:k+96, :5]
                assert len(hist)==672 and len(forecast)==96 and hist.time.max()<forecast.time.min()
                assert 'power_mw' not in forecast and 'lmd_ghi' not in forecast
                prev = reference.predict(old, hist, forecast)
                pred = solution.predict(new, hist, forecast)
                assert pred.shape == (96,) and np.isfinite(pred).all()
                cap = forecast.capacity_mw.to_numpy()
                assert ((0 <= pred) & (pred <= cap)).all()
                diff = np.max(np.abs(pred-prev))
                if name=='original':
                    assert np.array_equal(pred, prev)
                y = g.power_mw.iloc[k:k+96].to_numpy()
                loss = lambda p: 100 * np.mean(np.abs(p-y)/cap)
                records.append(dict(cutoff=start, site=site, day=day, date=str(forecast.time.iloc[0].date()),
                                    scenario=name, previous=loss(prev), submitted=loss(pred), max_delta_mw=diff))
    return records


def main():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(exist_ok=True)
    jobs = [(a,b,c,CHANGES[i::3]) for a,b,c in FOLDS for i in range(3)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = [row for batch in pool.map(replay, jobs) for row in batch]
    result = pd.DataFrame(runs).sort_values(['scenario','cutoff','site','day'])
    assert len(result)==909*len(CHANGES)
    result.to_csv(OUT/'daily.csv',index=False)
    rows = []
    subsets = {
        'earlier_480': result[result.cutoff < 253],
        'daily_720': result[(result.cutoff < 333) & (result.day < 333)],
        'dec_93': result[result.cutoff == 333],
        'frozen_315': result[(result.cutoff == 253) & (result.day >= 260)]
    }
    for sel, sub in subsets.items():
        for name, g in sub.groupby('scenario'):
            old, new = g.previous.mean(), g.submitted.mean()
            rows.append(dict(sample=sel,scenario=name,n=len(g),previous=old,submitted=new,
                             relative_gain=100*(1-new/old),old_p95=g.previous.quantile(.95),
                             new_p95=g.submitted.quantile(.95),max_delta_mw=g.max_delta_mw.max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary.round(5).to_string(index=False))
    print('Submitted source SHA-256', hashlib.sha256((ROOT/'solution.py').read_bytes()).hexdigest())


if __name__=='__main__':
    main()

