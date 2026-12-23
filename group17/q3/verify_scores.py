"""Recompute model scores directly from the exported 15-minute predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'final_results'


def main():
    meta = json.loads((OUT/'replay.json').read_text(encoding='utf8'))
    for name, sha in meta['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha, name
    p = pd.read_csv(OUT/'predictions.csv', parse_dates=['time'])
    raw = pd.read_csv(ROOT/'train.csv', parse_dates=['time'])
    assert len(p) == 78048 and not p.duplicated(['site','time']).any()
    matches = p.merge(raw[['site','time','power_mw','capacity_mw']],
                      on=['site','time','capacity_mw'],validate='one_to_one')
    assert len(matches)==len(p)
    np.testing.assert_allclose(matches.truth,matches.power_mw,atol=1e-10)
    p['date'] = p.time.dt.strftime('%Y-%m-%d')
    keys = ['date','site','cutoff']
    assert (p.groupby(keys).size()==96).all()
    models = ['ridge','analog','no_vol','no_local','no_history','final']
    for m in models:
        p[m] = 100*(p[m]-p.truth).abs()/p.capacity_mw
    daily = p.groupby(keys)[models].mean().sort_index()
    saved = pd.read_csv(OUT/'cases.csv').set_index(keys).sort_index()
    assert daily.index.equals(saved.index)
    np.testing.assert_allclose(daily.to_numpy(),saved[models].to_numpy(),atol=1e-10,rtol=0)
    summary = pd.read_csv(OUT/'summary.csv').set_index('sample')
    p['day']=(p.time.dt.normalize()-raw.time.min()).dt.days
    p['offset']=(p.day-p.cutoff)%8
    d=p[p.cutoff<333]
    dec=p[p.cutoff==333]
    for name, group in [('daily_720',d), ('dev_480',d[d.cutoff<253]),('later_240',d[d.cutoff==253]),
                        ('sparse_90',d[d.offset==7]), ('dec_93',dec), ('default_12',dec[dec.offset==7])]:
        score = group.groupby('site')[models].mean().mean()
        np.testing.assert_allclose(score,summary.loc[name,models].astype(float),rtol=0,atol=1e-10)
    offsets=d.groupby(['offset','site'])[models].mean().groupby('offset').mean()
    offsets['gain_pp']=offsets.analog-offsets.final
    offsets.to_csv(OUT/'offsets.csv')
    print('Matched source hashes, 78,048 actuals, 813 cases and all six main summaries.')
    print('Every-eighth-day comparisons, 90 station-days per offset')
    print(offsets[['analog','final','gain_pp']].round(4).to_string())


if __name__ == '__main__':
    main()
