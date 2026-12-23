"""Additional diagnostics on saved official predictions; no upstream refit.

The scenario-selection idea was proposed after seeing the test results.
Threshold and per-group winners below use validation only, but the test remains
an exploratory reuse, not an untouched confirmation set.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'research_results'
METHODS=['SeasonalNaive','AutoRidge','WeatherRidge']


def main():
    OUT.mkdir(exist_ok=True)
    val=pd.read_csv(ROOT/'validation_points.csv',parse_dates=['ds','origin'])
    test=pd.read_csv(ROOT/'test_points.csv',parse_dates=['ds','origin'])
    threshold=float(val.groupby('origin').change.first().median())
    records=[]; selected={}
    for label in ['small','large']:
        sub=val[(val.change>threshold)==(label=='large')]
        errors={m:float((sub[m]-sub.y).abs().mean()) for m in METHODS}
        selected[label]=min(errors,key=errors.get)
        records.extend(dict(scenario=label,method=m,validation_mae=v,chosen=m==selected[label]) for m,v in errors.items())
    pd.DataFrame(records).to_csv(OUT/'scenario_selection.csv',index=False)
    predictions=np.where(test.change>threshold,test[selected['large']],test[selected['small']])
    err=predictions-test.y.to_numpy()
    info=dict(threshold=threshold,threshold_unit='W/m^2',selected=selected,
              test_mae=float(np.abs(err).mean()),test_rmse=float(np.sqrt(np.mean(err**2))),
              windows=32,points=len(test),status='post-hoc analysis; the idea was proposed after seeing test results')
    proposed=np.where(test.change>threshold,test.WeatherRidge,test.SeasonalNaive)
    info['test_inspired_fixed_mapping_mae']=float(np.mean(np.abs(proposed-test.y)))
    info['test_inspired_fixed_mapping']='small: SeasonalNaive; large: WeatherRidge; not selected by validation'
    (OUT/'scenario_selection.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    test.assign(ScenarioSelected=predictions).to_csv(OUT/'scenario_predictions.csv',index=False)
    win=[]
    for (origin,sub) in test.groupby('origin'):
        e={m:float((sub[m]-sub.y).abs().mean()) for m in METHODS}
        win.append(dict(origin=origin,disagreement=sub.change.iloc[0],
                        naive_minus_weather=e['SeasonalNaive']-e['WeatherRidge'],**e))
    pd.DataFrame(win).to_csv(OUT/'disagreement_windows.csv',index=False)
    test['local_time']=test.ds.dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai')
    errors=test[METHODS].sub(test.y,axis=0).abs()
    errors['local_clock']=test.local_time.dt.strftime('%H:%M')
    errors['lead']=test.lead
    clock=errors.groupby('local_clock')[METHODS].mean()
    clock.to_csv(OUT/'clock_mae.csv')
    # Every lead maps to one clock in this experiment: no separate horizon effect.
    assert test.groupby('lead').local_time.apply(lambda s:s.dt.strftime('%H:%M').nunique()).eq(1).all()
    assert test.origin.dt.strftime('%H:%M').nunique()==1
    utc=test[test.ds.eq(pd.Timestamp('2019-05-12 05:30:00'))].iloc[0]
    assert abs(utc.y-.246)<.0005 # the report rounds the stored value to 3 decimals
    check=dict(csv_timestamp='2019-05-12 05:30:00 UTC',beijing_timestamp=str(utc.local_time),power_mw=float(utc.y),
               test_origin_clock_utc=test.origin.dt.strftime('%H:%M').unique().tolist(),
               prediction_clock_start_beijing=test.groupby('origin').local_time.min().dt.strftime('%H:%M').unique().tolist(),
               time_conversion='presentation only; no changes to splits, ordering, or numerical predictions',
               horizon_clock_confounded=True)
    (OUT/'time_unit_check.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False,indent=2))
    print(json.dumps(check,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
