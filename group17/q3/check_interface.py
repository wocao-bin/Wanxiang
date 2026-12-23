"""Simulate offline input with public data. This is an interface test only."""
import pickle
import tempfile
import subprocess
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from run import load
import solution

def check():
    df = load('train.csv')
    models = solution.fit(df)
    frozen = pickle.dumps(models)
    hist, future, expected = [], [], {}
    for s, g in df.groupby('site'):
        for j in range(12):
            case = g.iloc[768*j:768*(j+1)]
            name = f'{s}{j+1:02d}'
            h, f = case.iloc[:672], case.iloc[672:,:5]
            hist.append(h.assign(case_id=name))
            future.append(f.assign(case_id=name))
            pred = solution.predict(models,h,f)
            assert pred.shape == (96,) and np.isfinite(pred).all()
            assert ((pred>=0) & (pred<=f.capacity_mw.to_numpy())).all()
            expected[name] = pred
    for h, f in zip(hist[::-1], future[::-1]):
        name = f.case_id.iloc[0]
        h, f = h.drop(columns='case_id'), f.drop(columns='case_id')
        h = h.assign(time=h.time + pd.Timedelta(days=365))
        f = f.assign(time=f.time + pd.Timedelta(days=365))
        np.testing.assert_allclose(solution.predict(models,h,f),expected[name],atol=1e-10,rtol=0)
    assert pickle.dumps(models) == frozen
    print('OK: model unchanged, identical predictions in reverse order and shifted dates.')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        pd.concat(hist[::-1]).to_csv(p/'history.csv',index=False)
        pd.concat(future[::-1]).to_csv(p/'forecast.csv',index=False)
        subprocess.run([sys.executable,'run.py',tmp,str(p/'out.csv')],check=True)
        out = load(p/'out.csv')
        assert len(out)==36*96 and set(out.case_id)==set(expected)
        for name,g in out.groupby('case_id'):
            np.testing.assert_allclose(g.prediction_mw,expected[name],atol=1e-9)
        print('OK: 36 public-data mock cases, 3456 finite outputs. No blind score.')
if __name__ == '__main__':
    check()
