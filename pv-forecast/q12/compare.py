"""Aligned scenarios, frozen weather regression and error diagnostics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

source = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(source), str(source / 'examples')]
from pvod_split_pipeline import load_station

data = load_station(source/'dataset/PVOD/station00.csv')
assert len(data)==15802
data['previous'] = data.lmd_totalirrad.shift(96)
data['lag_power'] = data.y.shift(96)
data = data.set_index('ds')
methods = ['SeasonalNaive','AutoRidge','WeatherRidge']

def design(d):
    g = d.nwp_globalirrad.to_numpy()/1000
    b = d.nwp_directirrad.to_numpy()/1000
    return np.column_stack((g, b, g*g, g*d.nwp_temperature/25, g*d.nwp_humidity/100))

def align(raw):
    wide = raw.pivot(index=['origin','ds','lead','y'], columns='model',values='y_pred')
    p = wide[methods[:2]].reset_index().set_index('ds').sort_index()
    assert len(p)==32*96 and not p.isna().any().any()
    train = data.loc[data.index < p.index.min()]
    X = design(train)
    beta = np.linalg.solve(X.T@X + .1*np.eye(X.shape[1]), X.T@train.y.to_numpy())
    print('training rows',len(train),'coefficients',beta)
    p = p.join(data.drop(columns='y'))
    np.testing.assert_allclose(p.SeasonalNaive, p.lag_power, atol=1e-7)
    p['WeatherRidge'] = (design(p) @ beta).clip(0)
    p['change'] = (p.nwp_globalirrad-p.previous).abs().groupby(p.origin).transform('mean')
    return p

ref = Path('official')
val = align(pd.concat([pd.read_csv(ref/f'validation_{m}.csv',parse_dates=['origin','ds'])
                       for m in methods[:2]]))
test = align(pd.read_csv(ref/'test_comparison_forecasts.csv',parse_dates=['origin','ds']))
threshold = val.groupby('origin').change.first().median()
print('validation median',threshold)
scores = []
for phase,p in [('validation',val),('test',test)]:
    p['scenario'] = np.where(p.change > threshold,'large','small')
    for label,sub in [('all',p), *p.groupby('scenario')]:
        for m in methods:
            e = sub[m] - sub.y
            scores.append(dict(phase=phase,scenario=label,windows=sub.origin.nunique(),method=m,
                               mae=e.abs().mean(),rmse=np.sqrt((e**2).mean()),bias=e.mean()))
    p.to_csv(phase+'_points.csv')
summary = pd.DataFrame(scores)
summary.to_csv('scenarios.csv',index=False)
print(summary.round(5).to_string(index=False))
per = (test[methods].sub(test.y,axis=0)).abs().groupby(test.origin).mean()
per['average'] = per.mean(axis=1)
per = per.join(test.groupby('origin')[['change','scenario']].first())
per.to_csv('windows.csv')
worst = per.average.idxmax()
print(per.round(4).to_string())
case = test[test.origin==worst]
case.to_csv('case.csv')
print('Largest three-method average MAE',worst)
print(case[['y',*methods,'lmd_totalirrad','nwp_globalirrad','previous']].mean())
print(case.iloc[::4][['y',*methods,'lmd_totalirrad','nwp_globalirrad','previous']].round(3).to_string())

