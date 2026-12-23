"""Reproduce supplementary diagnostics and independent per-config timings.

No parameter selection. Run from any directory. psutil is optional (RSS only).
"""
from pathlib import Path
import json, platform, time, hashlib, pickle
import numpy as np
import pandas as pd
import analog as solution
from run import load
from sensitivity import BASE, GRIDS, CUTOFFS

ROOT = Path(__file__).resolve().parent

def main():
    cases = pd.read_csv(ROOT/'cases.csv')
    extended = cases[cases.cutoff < 333]
    records=[]
    for site, g in extended.groupby('site'):
        records.append(dict(site=site, cases=len(g), **{k:g[k].mean() for k in ['ridge','forecast','full']},
            wins_ridge=int((g.full<g.ridge).sum()), p50=g.full.quantile(.5),
            p90=g.full.quantile(.9), p95=g.full.quantile(.95)))
    pd.DataFrame(records).to_csv(ROOT/'station_diagnostics.csv', index=False)
    points=pd.read_csv(ROOT.parent/'q12/test_points.csv')
    daylight=[]
    for label, subset in [('small',points[points.scenario=='small']),('large',points[points.scenario=='large']),('all',points)]:
        d=subset[subset.lmd_totalirrad>0]
        daylight.append(dict(scenario=label,all_points=len(subset),daylight_points=len(d),
            **{model:float((d[model]-d.y).abs().mean()) for model in ['SeasonalNaive','AutoRidge','WeatherRidge']}))
    pd.DataFrame(daylight).to_csv(ROOT.parent/'q12/daylight_diagnostics.csv',index=False)
    df=load(ROOT/'train.csv')
    folds=[]
    for cutoff,blocks in CUTOFFS:
        boundary=df.time.min()+pd.Timedelta(days=cutoff)
        queries=[]
        for site,g in df[df.time>=boundary].groupby('site'):
            for k in range(blocks):
                b=g.iloc[k*768:(k+1)*768]
                queries.append((b.iloc[:672],b.iloc[672:][['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()))
        folds.append((df[df.time<boundary],queries))
    configs=pd.read_csv(ROOT/'sensitivity_summary.csv')
    timings=[]
    # Warm-up is excluded. Each config independently fits all four folds.
    solution.predict(solution.fit(folds[0][0]),*folds[0][1][0])
    for cfg in configs.to_dict('records'):
        times=[]
        for repeat in range(3):
            start=time.perf_counter()
            for train,queries in folds:
                model=solution.fit(train, template_power=cfg['template_power'])
                for history,forecast in queries:
                    solution.estimate(model,history,forecast,**{k:cfg[k] for k in BASE})
            times.append(time.perf_counter()-start)
        timings.append(dict(config=cfg['config'],median_seconds=float(np.median(times)),
                            min_seconds=min(times),max_seconds=max(times)))
    pd.DataFrame(timings).to_csv(ROOT/'sensitivity_timing.csv',index=False)
    start=time.perf_counter(); model=solution.fit(df); fit_seconds=time.perf_counter()-start
    model_bytes=pickle.dumps(model)
    a,b=folds[-1][1][0]
    samples=[]
    for _ in range(100):
        start=time.perf_counter(); pred=solution.predict(model,a,b); samples.append(time.perf_counter()-start)
    assert pickle.dumps(model)==model_bytes, 'predict modified fitted state'
    assert pred.shape==(96,) and np.isfinite(pred).all()
    assert ((pred>=0)&(pred<=b.capacity_mw.to_numpy())).all()
    rss=None
    try:
        import psutil
        rss=psutil.Process().memory_info().rss/2**20
    except ImportError:
        pass
    metadata=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        platform=platform.platform(),processor=platform.processor(),
        timing_protocol='3 warmed repeats, independent four fits and 102 predictions per config; excludes I/O, baseline, bootstrap; sequential; wall time',
        deterministic_model=True,bootstrap_rng='numpy.random.default_rng(42)',bootstrap_repeats=10000,
        full_train_fit_seconds=fit_seconds,predict_median_ms=float(np.median(samples))*1000,
        predict_p95_ms=float(np.quantile(samples,.95))*1000,predict_repeats=100,
        model_serialized_bytes=len(model_bytes),process_rss_mib=rss,
        memory_note='RSS is a post-run snapshot including Python, input data and diagnostics; not peak or algorithm-only memory',
        model_unchanged_after_predictions=True,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['train.csv','run.py','analog.py']})
    (ROOT/'audit_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(pd.DataFrame(records).to_string(index=False))
    print(pd.DataFrame(daylight).to_string(index=False))
    print(pd.DataFrame(timings).to_string(index=False))
    print(json.dumps(metadata,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
