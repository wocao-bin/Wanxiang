"""One-factor sensitivity on the original 102 chronological development cases.

Run from any working directory: python q3/sensitivity.py.
The sweep is descriptive. It does not select or change predict() defaults.
"""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import analog as solution
import baseline
from run import load

ROOT = Path(__file__).resolve().parent
BASE = dict(template_power=1.15, residual_weight=.45, history_width_scale=1.)
GRIDS = dict(residual_weight=[0., .25, .45, .75, 1.],
             history_width_scale=[.5, .75, 1., 1.25, 1.5, 2.],
             template_power=[.85, 1., 1.15, 1.3, 1.45])
CUTOFFS = [(93, 10), (173, 10), (253, 10), (333, 4)]


def run_experiment():
    df = load(ROOT/'train.csv')
    # Define every one-factor configuration before evaluating any result.
    configs = [dict(config='reference', factor='reference', value=0., **BASE)]
    for factor, values in GRIDS.items():
        for value in values:
            if value != BASE[factor]:
                configs.append(dict(config=f'{factor}_{value:g}', factor=factor,
                                    value=value, **(BASE | {factor: value})))
    records = []
    for cutoff, blocks in CUTOFFS:
        boundary = df.time.min() + pd.Timedelta(days=cutoff)
        train = df[df.time < boundary]
        # Template changes affect both training-library and query features.
        models = {power: solution.fit(train, template_power=power)
                  for power in sorted({c['template_power'] for c in configs})}
        ridge = baseline.fit(train)
        for site, group in df[df.time >= boundary].groupby('site'):
            for k in range(blocks):
                block = group.iloc[k*768:(k+1)*768]
                history, target = block.iloc[:672], block.iloc[672:]
                forecast = target[['site','time','capacity_mw','nwp_ghi','nwp_temp']].copy()
                truth = target.power_mw.to_numpy()
                cap = float(forecast.capacity_mw.iloc[0])
                base_pred = baseline.predict(ridge, history, forecast)
                ridge_loss = np.mean(np.abs(base_pred-truth))*100/cap
                direct = solution.predict(models[BASE['template_power']], history, forecast)
                for cfg in configs:
                    params = {key: cfg[key] for key in BASE}
                    pred = solution.estimate(models[params['template_power']], history,
                                             forecast, **params)
                    assert pred.shape == (96,) and np.isfinite(pred).all()
                    assert ((pred >= 0) & (pred <= cap)).all()
                    if cfg['config'] == 'reference':
                        np.testing.assert_array_equal(pred, direct)
                    records.append(dict(**cfg, cutoff=cutoff, site=site,
                                        date=forecast.time.iloc[0].date().isoformat(),
                                        nmae=np.mean(np.abs(pred-truth))*100/cap,
                                        ridge_nmae=ridge_loss))
    cases = pd.DataFrame(records)
    original = pd.read_csv(ROOT/'cases.csv')
    ref = cases[cases.config == 'reference'].merge(original, on=['cutoff','site','date'])
    assert len(ref) == 102
    np.testing.assert_allclose(ref.nmae, ref.full, atol=1e-10, rtol=0)
    summary = []
    for cfg in configs:
        selected = cases[cases.config == cfg['config']]
        record = dict(cfg)
        for name, subset in [('extended',selected[selected.cutoff < 333]),
                             ('default',selected[selected.cutoff == 333])]:
            # Match official scoring: within-site mean, then equal site weights.
            record[name+'_nmae'] = subset.groupby('site').nmae.mean().mean()
            record[name+'_ridge'] = subset.groupby('site').ridge_nmae.mean().mean()
            record[name+'_cases'] = len(subset)
        for cutoff,_ in CUTOFFS:
            record[f'cutoff_{cutoff}'] = selected[selected.cutoff==cutoff].groupby('site').nmae.mean().mean()
        summary.append(record)
    summary = pd.DataFrame(summary)
    cases.to_csv(ROOT/'sensitivity_cases.csv', index=False)
    summary.to_csv(ROOT/'sensitivity_summary.csv', index=False)
    metadata = dict(protocol='one factor at a time; development diagnostics, no model selection',
                    reference=BASE, grids=GRIDS, configs=len(configs),
                    cases_per_config=102, prediction_points_per_config=9792,
                    total_case_predictions=len(cases), seed='none; deterministic',
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    original_default_predictions_verified=True)
    (ROOT/'sensitivity_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(summary[['config','extended_nmae','default_nmae','cutoff_93','cutoff_173','cutoff_253']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == '__main__':
    run_experiment()
