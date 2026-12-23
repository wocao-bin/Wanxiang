"""Recreate the proxy weather plot and C-site comparison in the report."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import solution

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'final_results'


def posterior(model, h, f):
    line, _, trans, prior, emission, _, _ = model
    state = solution._observed(h, solution._geometry(h), line)[0][-1]
    feature = solution._forecast(solution._geometry(f))[0][0]
    ll = []
    for center, prec, logdet in emission:
        diff = feature - center
        ll.append(-.5 * (diff @ prec @ diff + logdet))
    like = np.exp(ll - np.max(ll))
    def update(pr):
        w = pr * like
        return (w / w.sum()).tolist()
    return dict(last_state=int(state), feature=feature.tolist(),
                sample_prior=prior.tolist(), transition_prior=trans[state].tolist(),
                without_history=update(prior), with_history=update(trans[state]))


def main():
    (ROOT.parent / 'report').mkdir(exist_ok=True)
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'], 'font.size':11,
                         'pdf.fonttype':42, 'axes.spines.top':False,'axes.spines.right':False})
    df = pd.read_csv(ROOT/'train.csv', parse_dates=['time'])
    first = df[df.time < pd.Timestamp('2025-04-04')]
    line = solution.fit(first)[0]
    geo = solution._geometry(first)
    feature, _ = solution._forecast(geo)
    state = solution._observed(first, geo, line)[0]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), layout='constrained')
    colors = ['#195A92','#B1481A','#097567']
    for k, name in enumerate(['偏暗','波动','明亮']):
        idx = state == k
        axes[0].scatter(feature[idx,0], np.exp(feature[idx,1]), color=colors[k],
                        s=15, alpha=.80, label=name, linewidths=0)
    axes[0].set(xlabel='预报变换值的日均水平', ylabel='预报创新项标准差',
                title='首轮训练期的 279 个站日')
    axes[0].legend(frameon=False,ncol=3,loc='upper left',fontsize=9,handletextpad=.3)
    axes[0].set_ylim(.09,.315)
    pts = pd.read_csv(OUT/'predictions.csv', parse_dates=['time'])
    day = pts[(pts.site=='C') & (pts.time.dt.strftime('%Y-%m-%d')=='2025-09-02')]
    assert len(day)==96
    for key, name, color, style in [('truth','实测','#111111','-'),('final','提交模型',colors[1],'--'),
                                     ('no_history','去掉昨日先验',colors[0],':')]:
        axes[1].plot(np.arange(96)*.25, day[key], label=name,color=color,lw=2,ls=style)
    axes[1].set(title='9 月 2 日的 C 站仍然低估回升',xlabel='当地时刻',ylabel='功率（MW）',
                xticks=[6,9,12,15,18,21],xlim=(5,21),ylim=(-.3,max(day.truth)*1.32))
    axes[1].legend(frameon=False,loc='upper center',ncol=3,fontsize=9,handlelength=1.6,columnspacing=1)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.24)
    fig.savefig(ROOT.parent/'report'/'final_detail.pdf')
    fig.savefig(ROOT.parent/'report'/'final_detail.png',dpi=200)
    plt.close(fig)
    model=solution.fit(df[df.time < pd.Timestamp('2025-06-23')])
    c=df[df.site=='C']
    h=c[(c.time>='2025-09-01')&(c.time<'2025-09-02')]
    f=c[(c.time>='2025-09-02')&(c.time<'2025-09-03')].iloc[:,:5]
    diag=posterior(model,h,f)
    print(diag)
    (OUT/'case_c.json').write_text(json.dumps(diag,indent=2),encoding='utf8')


if __name__=='__main__':
    main()

