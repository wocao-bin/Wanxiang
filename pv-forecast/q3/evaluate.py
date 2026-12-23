"""Chronological evaluation. Run inside q3."""
import numpy as np
import pandas as pd
import baseline
import analog as solution
from run import load

def evaluate(df):
    scores, points = [], []
    for cutoff, blocks in [(93,10), (173,10), (253,10), (333,4)]:
        start = df.time.min() + pd.Timedelta(days=cutoff)
        train = df[df.time < start]
        models = solution.fit(train)
        base = baseline.fit(train)
        for site, group in df[df.time >= start].groupby('site'):
            for k in range(blocks):
                block = group.iloc[k*768:(k+1)*768]
                h, target = block.iloc[:672], block.iloc[672:]
                f = target.iloc[:, :5].copy()
                preds = dict(naive=h.power_mw.to_numpy()[-96:],
                             ridge=baseline.predict(base,h,f))
                for mode in ['level','forecast','yesterday','full']:
                    preds[mode] = solution.estimate(models,h,f,mode)
                assert np.array_equal(preds['full'],solution.predict(models,h,f))
                assert all(v.shape == (96,) and np.isfinite(v).all() for v in preds.values())
                y = target.power_mw.to_numpy()
                cap = f.capacity_mw.iloc[0]
                rec = dict(cutoff=cutoff,site=site,date=f.time.iloc[0].date(),
                           nwp=f.nwp_ghi.mean(),actual=target.lmd_ghi.mean(),
                           previous=h.lmd_ghi.iloc[-96:].mean())
                for name, pred in preds.items():
                    rec[name] = np.mean(np.abs(y-pred))*100/cap
                scores.append(rec)
                points.append(f.assign(cutoff=cutoff, power_mw=y, lmd_ghi=target.lmd_ghi, **preds))
    return pd.DataFrame(scores), pd.concat(points,ignore_index=True)

if __name__ == '__main__':
    df = load('train.csv')
    assert df.shape == (105120,8) and not df.isna().any().any()
    assert df.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    scores, points = evaluate(df)
    cols = list(scores.columns[6:])
    print(scores.groupby('cutoff')[cols].mean().round(5))
    print(scores[scores.cutoff == 333].round(3).to_string(index=False))
    extra = scores[scores.cutoff < 333]
    print(extra.groupby('site')[cols].mean().round(5))
    print(extra[cols].mean(),(extra.full < extra.ridge).sum())
    print(scores[scores.cutoff == 333].groupby('site')[cols].mean().round(5))
    # Retrospective stratification only. No actual value enters predict().
    shift = (extra.actual-extra.previous).abs() > 60
    print(extra.groupby(shift)[cols].mean(), shift.value_counts())
    print(extra.loc[(extra.full-extra.forecast).idxmax()])
    by_date = extra.groupby('date')[cols].mean()
    rng = np.random.default_rng(42)
    ix = rng.integers(0,len(by_date),size=(10000,len(by_date)))
    for ref in ('ridge','forecast','yesterday'):
        diff = (by_date[ref] - by_date.full).to_numpy()
        print(ref,'minus full',diff.mean(),np.quantile(diff[ix].mean(1),[.025,.975]))
    scores.to_csv('cases.csv',index=False)
    points.to_csv('predictions.csv',index=False)

