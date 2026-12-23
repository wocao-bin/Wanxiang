"""Rolling replay of the submitted interface. Requires only NumPy and pandas."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import analog
import baseline
import solution

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'final_results'
METHODS = ['ridge', 'analog', 'no_vol', 'no_local', 'no_history', 'final']


def interval(data, ref, length, repeats=10000):
    rng = np.random.default_rng(42)
    samples = np.zeros(repeats)
    total = 0
    for _, g in data.groupby('cutoff'):
        daily = g.groupby('date')[[ref, 'final']].mean()
        diff = (daily[ref] - daily.final).to_numpy()
        n = len(diff)
        starts = rng.integers(0, n - length + 1, (repeats, int(np.ceil(n/length))))
        idx = (starts[:, :, None] + np.arange(length)).reshape(repeats, -1)[:, :n]
        samples += diff[idx].sum(1)
        total += n
    low, high = np.quantile(samples / total, [.025, .975])
    return dict(reference=ref, block=length, dates=total, repeats=repeats,
                gain_pp=(data[ref] - data.final).mean(), low=low, high=high)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / 'train.csv', parse_dates=['time'])
    results, points, params = [], [], {}
    for cutoff, end in [(93, 173), (173, 253), (253, 333), (333, 365)]:
        train = df[df.time < df.time.min() + pd.Timedelta(days=cutoff)]
        model, old, ridge = [m.fit(train) for m in (solution, analog, baseline)]
        line, power, trans, prior, emission, coef, sigma = model
        params[str(cutoff)] = dict(line=line, station_power=power, transition=trans,
                                   prior=prior, centers=[e[0] for e in emission],
                                   covariances=[np.linalg.inv(e[1]) for e in emission],
                                   regression=coef.T, noise=sigma)
        for site, g in df.groupby('site'):
            for day in range(cutoff if cutoff < 333 else 334, end):
                h = g.iloc[(day-7)*96:day*96].copy()
                label = g.iloc[day*96:(day+1)*96]
                f = label[['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']].copy()
                assert (len(h), len(f)) == (672, 96) and h.time.max() < f.time.min()
                assert not {'lmd_ghi', 'power_mw', 'lmd_temp'} & set(f.columns)
                pred = dict(ridge=baseline.predict(ridge, h, f), analog=analog.predict(old, h, f),
                            no_vol=solution.estimate(model, h, f, use_vol=False),
                            no_local=solution.estimate(model, h, f, use_local=False),
                            no_history=solution.estimate(model, h, f, use_history=False),
                            final=solution.predict(model, h, f))
                cap, truth = f.capacity_mw.to_numpy(), label.power_mw.to_numpy()
                for y in pred.values():
                    assert y.shape == (96,) and np.isfinite(y).all()
                assert ((pred['final'] >= 0) & (pred['final'] <= cap)).all()
                score = {name: float(np.mean(np.abs(y-truth)/cap)*100) for name,y in pred.items()}
                # Post-hoc diagnostic only. All six predictions already exist.
                delta = abs(label.lmd_ghi.mean() - h.lmd_ghi.iloc[-96:].mean())
                group = 'stable' if delta <= 60 else 'large_change'
                results.append(dict(cutoff=cutoff, site=site, day=day, date=str(f.time.iloc[0].date()),
                                    sparse=(day-cutoff)%8 == 7, **score, scenario=group))
                points.append(f[['site','time','capacity_mw']].assign(cutoff=cutoff, truth=truth, **pred))
    cases = pd.DataFrame(results)
    keys = ['date', 'site', 'cutoff']
    assert len(cases) == 813 and not cases.duplicated(keys).any()
    # An independent replay can cross-check this run, but is not a prerequisite.
    reference_path = ROOT / 'research_results' / 'daily_cases.csv'
    if reference_path.exists():
        other = pd.read_csv(reference_path)
        check = cases.merge(other, on=keys, validate='one_to_one')
        assert len(check) == len(other) == len(cases)
        np.testing.assert_allclose(check.ridge_x, check.ridge_y, rtol=0, atol=1e-10)
        np.testing.assert_allclose(check.analog, check.history7, rtol=0, atol=1e-10)
        assert (check.scenario_x == check.scenario_y).all()
    cases.to_csv(OUT/'cases.csv', index=False)
    pd.concat(points).to_csv(OUT/'predictions.csv', index=False)
    mainset = cases[cases.cutoff < 333]
    dec = cases[cases.cutoff == 333]
    subsets = {'dev_480': mainset[mainset.cutoff < 253], 'later_240': mainset[mainset.cutoff == 253],
               'daily_720': mainset, 'sparse_90': mainset[mainset['sparse']],
               'dec_93': dec, 'default_12': dec[dec['sparse']]}
    for col in ['cutoff', 'site', 'scenario']:
        for name, subset in mainset.groupby(col):
            subsets[f'{col}_{name}'] = subset
    rows = []
    for name, g in subsets.items():
        scores = g.groupby('site')[METHODS].mean().mean().to_dict()
        if name.startswith('scenario_'):
            scores = g[METHODS].mean().to_dict()  # descriptive, per station-day
        rows.append(dict(sample=name, n=len(g), **scores,
                         gain_pct=100*(1-scores['final']/scores['analog']),
                         wins=int((g.final < g.analog).sum())))
    table = pd.DataFrame(rows)
    print(table.round(5).to_string(index=False))
    table.to_csv(OUT/'summary.csv', index=False)
    cis = pd.DataFrame([dict(sample=name, **interval(subsets[name], ref, length))
                       for name in ['daily_720', 'later_240', 'dec_93']
                       for ref in METHODS[:-1] for length in [3, 7, 14]])
    print(cis[(cis.block==7) & ((cis['sample']=='daily_720') | (cis.reference=='analog'))].round(5))
    cis.to_csv(OUT/'intervals.csv', index=False)
    meta = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest()
                        for k in ['run.py','train.csv','solution.py','analog.py','baseline.py','validate_final.py']},
                bootstrap_seed=42, fitted_parameters=params)
    (OUT/'replay.json').write_text(json.dumps(meta, indent=2, default=lambda x:x.tolist()), encoding='utf8')


if __name__ == '__main__':
    main()

