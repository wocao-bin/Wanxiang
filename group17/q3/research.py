"""Reproduce added rolling, history-window, HMM and early-frozen gate studies.

Run from any working directory: python q3/research.py
This study uses the archived analogue predictor in analog.py.
"""
from pathlib import Path
import json, time, platform, hashlib
import numpy as np
import pandas as pd
import scipy, sklearn
import analog as solution, baseline, hmm_model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'research_results'
MODELS=['ridge','history0','history1','history3','history7','hmm','gate']


def native(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    raise TypeError(type(obj).__name__)


def dump(path,obj):
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)): return [clean(v) for v in x]
        if isinstance(x,np.generic): x=x.item()
        if isinstance(x,float) and not np.isfinite(x): return str(x)
        return x
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def fit_analog(train):
    model=solution.fit(train)
    envelope,coef,lib=model
    triples=[]; observations=[]
    for site,d in train.groupby('site',sort=True):
        d=d.sort_values('time')
        g=solution.days(d,'lmd_ghi'); f=solution.days(d,'nwp_ghi')
        scale=np.polyval(envelope,solution.length(f)).clip(100)
        assert np.array_equal(solution.length(f),solution.length(g))
        q=solution.irradiance_index(g,scale)
        z=f.sum(1)/solution.length(f)/scale
        observations.append(np.column_stack((q,z)))
        prev=np.lib.stride_tricks.sliding_window_view(q,8)[:,:7]
        triples.extend(prev[:,-3:].mean(1))
    lib3=lib.copy(); lib3[:,5]=triples
    return dict(model=model,library3=lib3,observations=np.array(observations))


def prepare(bundle,h,f):
    envelope,coef,lib=bundle['model']
    fore=solution.days(f,'nwp_ghi')
    scale=np.polyval(envelope,solution.length(fore)).clip(100)
    x,shape=solution.features(fore,scale,solution.days(f,'nwp_temp'))
    g=solution.days(h,'lmd_ghi')
    q=solution.irradiance_index(g,np.polyval(envelope,solution.length(g)).clip(100))
    hfore=solution.days(h,'nwp_ghi')
    hz=hfore.sum(1)/solution.length(hfore)/np.polyval(envelope,solution.length(hfore)).clip(100)
    return dict(fore=fore,scale=scale,x=x,shape=shape,q=q,hobs=np.column_stack((q,hz)),
                temp=solution.days(f,'nwp_temp'),coef=coef[f.site.iloc[0]],
                cap=f.capacity_mw.to_numpy())


def median(bundle,ctx,window):
    lib=bundle['library3'] if window==3 else bundle['model'][2]
    lastmean=ctx['q'][-window:].mean() if window else 0.
    query=np.r_[ctx['x'][0],ctx['q'][-1],lastmean]
    dim={0:4,1:5,3:6,7:6}[window]
    widths=np.array([.10,.55,.65,.04,.18,.50])
    distance=np.sum(((lib[:,:dim]-query[:dim])/widths[:dim])**2,axis=1)
    weights=np.exp(-.5*(distance-distance.min()))
    order=lib[:,-1].argsort()
    return lib[order[np.searchsorted(weights[order].cumsum(),.5*weights.sum())],-1]


def restore(ctx,q):
    ghi=ctx['scale'][0]*q*ctx['shape']+.45*(ctx['fore']-ctx['scale'][0]*ctx['x'][0,0]*ctx['shape'])
    ratio=solution.conversion(ghi.clip(0),ctx['temp'])@ctx['coef']
    return ratio.clip(0,1)*ctx['cap']


def gate_q(ctx,q0,q7,td,tv):
    delta=abs(ctx['x'][0,0]-ctx['q'][-1]); vol=ctx['q'].std()
    weight=np.exp(-(delta/td)**2-(vol/tv)**2)
    return weight*q7+(1-weight)*q0,weight


def blocks(df,begin,end):
    for site,d in df.groupby('site',sort=True):
        d=d.sort_values('time').reset_index(drop=True)
        for day in range(begin,end):
            h=d.iloc[(day-7)*96:day*96].copy()
            target=d.iloc[day*96:(day+1)*96].copy()
            f=target[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
            assert len(h)==672 and len(f)==96 and h.time.max()<f.time.min()
            yield day,site,h,f,target


def tune_gate(df):
    # Jan-Feb fit; Mar 1-Apr 3 tune. Entirely before first reported fold.
    bundle=fit_analog(df[df.time<df.time.min()+pd.Timedelta(days=59)])
    grid=[.1,.2,.4,.8,np.inf]
    losses={(td,tv):[] for td in grid for tv in grid}
    reference={k:[] for k in ['history0','history7']}
    for day,site,h,f,target in blocks(df,59,93):
        ctx=prepare(bundle,h,f); q0=median(bundle,ctx,0); q7=median(bundle,ctx,7)
        y=target.power_mw.to_numpy()
        loss=lambda pred:float(np.mean(np.abs(pred-y)/ctx['cap'])*100)
        reference['history0'].append(loss(restore(ctx,q0)))
        reference['history7'].append(loss(restore(ctx,q7)))
        for td,tv in losses:
            q,_=gate_q(ctx,q0,q7,td,tv)
            losses[td,tv].append(loss(restore(ctx,q)))
    rows=[dict(tau_delta=td,tau_vol=tv,nmae=np.mean(values)) for (td,tv),values in losses.items()]
    table=pd.DataFrame(rows); table.to_csv(OUT/'gate_selection.csv',index=False)
    best=min(losses,key=lambda key:np.mean(losses[key]))
    return best,dict(fit='2025-01-01/2025-02-28',selection='2025-03-01/2025-04-03',
                    cases=102,grid=grid,chosen=best,selection_nmae=np.mean(losses[best]),
                    reference={k:np.mean(v) for k,v in reference.items()})


def block_bootstrap(data,reference,method,length=7,repeats=10000):
    """Paired, non-circular moving-date blocks, stratified by training fold.

    Same-day three sites are averaged first; blocks never cross fit boundaries.
    """
    rng=np.random.default_rng(42); samples=np.zeros(repeats); total=0
    for cutoff,g in data.groupby('cutoff',sort=True):
        daily=g.groupby('date',sort=True)[[reference,method]].mean()
        diff=(daily[reference]-daily[method]).to_numpy(); n=len(diff)
        ell=min(length,n)
        starts=rng.integers(0,n-ell+1,size=(repeats,int(np.ceil(n/ell))))
        indices=(starts[:,:,None]+np.arange(ell)).reshape(repeats,-1)[:,:n]
        samples+=diff[indices].sum(1); total+=n
    point=float((data[reference]-data[method]).mean())
    ci=np.quantile(samples/total,[.025,.975])
    return dict(reference=reference,method=method,block_days=length,improvement_pp=point,
                lo=ci[0],hi=ci[1],dates=total,repeats=repeats)


def main():
    started=time.perf_counter(); OUT.mkdir(exist_ok=True)
    checks=hmm_model.selfcheck()
    df=pd.read_csv(ROOT/'train.csv',parse_dates=['time'])
    assert df.shape==(105120,8) and not df.isna().any().any()
    assert df.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    thresholds,gate_meta=tune_gate(df)
    print('Early-frozen gate',gate_meta,flush=True)
    records=[]; candidates=[]; params={}; points=[]
    for cutoff,end in [(93,173),(173,253),(253,333),(333,365)]:
        train=df[df.time<df.time.min()+pd.Timedelta(days=cutoff)]
        bundle=fit_analog(train); ridge=baseline.fit(train)
        hmm,cands=hmm_model.fit(bundle['observations'])
        params[str(cutoff)]=hmm
        for m in cands:
            candidates.append(dict(cutoff=cutoff,**{k:m[k] for k in ['k','seed','bic','loglik','iterations','converged']}))
        print('HMM fold',cutoff,'K',hmm['k'],'BIC',round(hmm['bic'],3),flush=True)
        begin=cutoff if cutoff<333 else 334 # December 1-31, not November 30.
        for day,site,h,f,target in blocks(df,begin,end):
            ctx=prepare(bundle,h,f)
            qs={k:median(bundle,ctx,k) for k in (0,1,3,7)}
            preds={'ridge':baseline.predict(ridge,h,f)}
            preds.update({f'history{k}':restore(ctx,q) for k,q in qs.items()})
            preds['hmm']=restore(ctx,hmm_model.conditional_median(hmm,ctx['hobs'],ctx['x'][0,0]))
            qgate,weight=gate_q(ctx,qs[0],qs[7],*thresholds)
            preds['gate']=restore(ctx,qgate)
            if day==begin:
                for k,mode in [(0,'forecast'),(1,'yesterday'),(7,'full')]:
                    np.testing.assert_allclose(preds[f'history{k}'],solution.estimate(bundle['model'],h,f,mode),atol=1e-12)
            assert all(p.shape==(96,) and np.isfinite(p).all() and ((p>=0)&(p<=ctx['cap'])).all() for p in preds.values())
            y=target.power_mw.to_numpy()
            change=abs(target.lmd_ghi.mean()-h.lmd_ghi.iloc[-96:].mean())
            rec=dict(cutoff=cutoff,site=site,date=str(f.time.iloc[0].date()),day=day,
                     actual_change=change,scenario='stable' if change<=60 else 'large_change',
                     delta=abs(ctx['x'][0,0]-ctx['q'][-1]),vol=ctx['q'].std(),gate_weight=weight,
                     original_sparse=(day-cutoff)%8==7)
            rec.update({m:np.mean(np.abs(p-y)/ctx['cap'])*100 for m,p in preds.items()})
            records.append(rec)
            # Point predictions permit external score recomputation and plots.
            points.append(f.assign(cutoff=cutoff,power_mw=y,**preds))
        print('Completed fold',cutoff,flush=True)
    scores=pd.DataFrame(records)
    scores.to_csv(OUT/'daily_cases.csv',index=False)
    pd.concat(points,ignore_index=True).to_csv(OUT/'daily_predictions.csv',index=False)
    pd.DataFrame(candidates).to_csv(OUT/'hmm_selection.csv',index=False)
    dump(OUT/'hmm_parameters.json',params)
    # Original records must remain reproducible, including C 2025-09-02.
    old=pd.read_csv(ROOT/'cases.csv')
    merged=old.merge(scores,on=['cutoff','site','date'],validate='one_to_one')
    assert len(merged)==102
    for before,after in [('forecast','history0'),('yesterday','history1'),('full','history7')]:
        np.testing.assert_allclose(merged[before],merged[after],atol=1e-10,rtol=0)
    checks['all_102_original_analogue_scores']=True
    ext=scores[scores.cutoff<333]; dec=scores[scores.cutoff==333]
    assert len(ext)==720 and len(dec)==93 and ext.date.nunique()==240
    summary=[]
    for name,g in [('daily_720',ext),('sparse_90',ext[ext.original_sparse]),
                   ('december_93',dec),('december_sparse_12',dec[dec.original_sparse])]:
        for method in MODELS: summary.append(dict(sample=name,method=method,n=len(g),nmae=g[method].mean()))
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    scenario=ext.groupby('scenario')[MODELS].mean().join(ext.groupby('scenario').size().rename('n'))
    scenario.to_csv(OUT/'history_weather.csv')
    ext.groupby('site')[MODELS].mean().to_csv(OUT/'station_means.csv')
    intervals=[]
    for ell in (3,7,14):
        for ref,m in [('ridge','history7'),('history0','history7'),('history1','history7'),
                      ('history7','gate'),('history0','hmm')]:
            intervals.append(block_bootstrap(ext,ref,m,ell))
    pd.DataFrame(intervals).to_csv(OUT/'block_intervals.csv',index=False)
    c=old[(old.cutoff<333)&(old.site=='C')]
    failed=c[c.date=='2025-09-02'].iloc[0]
    rest=c[c.date!='2025-09-02']
    diagnostic=dict(c_station_full_minus_forecast=(c.full-c.forecast).mean(),
                    failed_day_full=float(failed.full),failed_day_forecast=float(failed.forecast),
                    failed_day_contribution_pp=float((failed.full-failed.forecast)/30),
                    remaining_29_full_minus_forecast=(rest.full-rest.forecast).mean(),
                    oracle_sparse=float(np.where((old[old.cutoff<333].actual-old[old.cutoff<333].previous).abs()>60,
                                                 old[old.cutoff<333].forecast,old[old.cutoff<333].full).mean()))
    dump(OUT/'diagnostics.json',diagnostic)
    metadata=dict(protocol='Apr 4-Nov 29: 720 site-days; Dec 1-Dec 31: 93 site-days; frozen fit within each fold',
                  history_windows='same training records (all skip first 7 days); 0 forecast only, 1 previous q, 3 previous q plus 3-day mean, 7 previous q plus 7-day mean',
                  gate=gate_meta,checks=checks,hmm=dict(states=[2,3,4],seeds=[11,29,47],max_iter=300,tol=1e-5,covariance_eigen_floor=1e-5,
                  parameters='K^2+5K-1',selection='minimum training BIC across three seeds and K',prior='stationary at beginning of each supplied seven-day history'),
                  interval='paired non-circular moving blocks of dates within each fit fold, sites kept together, seed 42, 10000 draws; lengths 3,7,14',
                  python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                  seconds=time.perf_counter()-started,
                  source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['train.csv','run.py','analog.py','research.py','hmm_model.py']})
    dump(OUT/'metadata.json',metadata)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(scenario.to_string(),flush=True)
    print(pd.DataFrame(intervals).query('block_days==7').to_string(index=False),flush=True)
    print(diagnostic,flush=True)
    print('Seconds:',metadata['seconds'],flush=True)


if __name__=='__main__': main()
