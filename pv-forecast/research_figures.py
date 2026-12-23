"""Generate report figures with black text and reproducible data sources."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'report'; Q=ROOT/'q3/research_results'; V=ROOT/'q12/research_results'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
    'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'text.color':'black',
    'axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
COLORS=['#2166ac','#e08214','#238b45','#9a3d87']


def save(fig,name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout(pad=.6)
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def line(ax,d,cols,labels,ylabel,clock_label):
    for i,(c,label) in enumerate(zip(cols,labels)):
        ax.plot(np.arange(96),d[c],label=label,color=COLORS[i],lw=1.6,
                ls=['-','--','-.',':'][i])
    ax.set_xticks(np.arange(0,96,12),d.index[::12].strftime('%H:%M'))
    ax.set_ylabel(ylabel);ax.set_xlabel(clock_label);ax.set_xlim(0,95)
    ax.legend(ncol=len(cols),fontsize=9,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.17))
    ax.grid(axis='y',alpha=.2)


def main():
    p=pd.read_csv(ROOT/'q12/test_points.csv',parse_dates=['ds'])
    p['local']=p.ds.dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai')
    d=p.iloc[:96].set_index('local')
    fig,ax=plt.subplots(figsize=(9,2.65))
    line(ax,d,['y','SeasonalNaive','AutoRidge'],['实测','昨日同期','AutoRidge'],'功率（MW）','北京时间（UTC+8）')
    save(fig,'window')
    d=pd.read_csv(ROOT/'q12/case.csv',parse_dates=['ds'])
    d.index=d.ds.dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai')
    fig,axes=plt.subplots(2,1,figsize=(9,4.35))
    line(axes[0],d,['y','SeasonalNaive','AutoRidge','WeatherRidge'],['实测','昨日同期','AutoRidge','气象岭回归'],'功率（MW）','')
    line(axes[1],d,['lmd_totalirrad','previous','nwp_globalirrad'],['当日实测','前日实测','当日预报'],'辐照度（W/m²）','北京时间（UTC+8）')
    save(fig,'weather')
    win=pd.read_csv(V/'disagreement_windows.csv')
    fig,ax=plt.subplots(figsize=(8.3,3.3))
    ax.scatter(win.disagreement,win.naive_minus_weather,s=35,c=COLORS[0],alpha=.8)
    ax.axhline(0,c='black',lw=.8)
    ax.axvline(82.7056,c=COLORS[1],ls='--',lw=1)
    ax.text(85,-.38,'验证阈值 82.71',fontsize=9,color='black')
    ax.set(xlabel='预报与前日实测分歧 D（W/m²）',ylabel='昨日同期 MAE − 气象岭回归 MAE（MW）')
    ax.grid(alpha=.15);save(fig,'disagreement')
    clock=pd.read_csv(V/'clock_mae.csv')
    fig,ax=plt.subplots(figsize=(9,2.5))
    for i,m in enumerate(['SeasonalNaive','AutoRidge','WeatherRidge']):
        ax.plot(np.arange(96),clock[m],label=['昨日同期','AutoRidge','气象岭回归'][i],color=COLORS[i])
    ax.set_xticks(np.arange(0,96,12),clock.local_clock.iloc[::12])
    ax.set(xlabel='北京时间（UTC+8）',ylabel='测试 MAE（MW）')
    ax.legend(ncol=3,frameon=False);ax.grid(alpha=.15);save(fig,'clock_error')
    history=pd.read_csv(Q/'history_weather.csv').set_index('scenario')
    fig,ax=plt.subplots(figsize=(8.3,3.1))
    for color,scenario,label in [(COLORS[0],'stable','变化较小，526 站日'),(COLORS[1],'large_change','变化较大，194 站日')]:
        ax.plot([0,1,3,7],[history.loc[scenario,f'history{k}'] for k in [0,1,3,7]],'o-',color=color,label=label)
    ax.set_xticks([0,1,3,7]);ax.set(xlabel='历史窗口（天）',ylabel='nMAE（%）')
    ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,'history_weather')
    ci=pd.read_csv(Q/'block_intervals.csv').query('block_days==7').iloc[[0,1,2,4]]
    fig,ax=plt.subplots(figsize=(8.7,2.8))
    ys=np.arange(4)
    ax.errorbar(ci.improvement_pp,ys,xerr=np.vstack((ci.improvement_pp-ci.lo,ci.hi-ci.improvement_pp)),
                fmt='o',capsize=5,color=COLORS[0])
    ax.set_yticks(ys,['完整相对岭回归','完整相对仅预报','七天相对昨日','HMM 相对仅预报'])
    ax.axvline(0,c='black',ls='--',lw=.8);ax.invert_yaxis()
    ax.set_xlabel('平均改善及 95% 分块区间（百分点，正值为改善）')
    ax.grid(axis='x',alpha=.2);save(fig,'intervals')
    params=json.loads((Q/'hmm_parameters.json').read_text())
    m=params['333'];mat=np.array(m['trans']);k=m['k']
    fig,ax=plt.subplots(figsize=(5,3.5))
    ax.imshow(mat,cmap='Blues',vmin=0,vmax=1)
    for i in range(k):
        for j in range(k):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='black',fontsize=12)
    ax.set_xticks(range(k),[f'状态 {i+1}' for i in range(k)]);ax.set_yticks(range(k),[f'状态 {i+1}' for i in range(k)])
    ax.set(xlabel='次日状态',ylabel='当日状态');save(fig,'transition')
    points=pd.read_csv(ROOT/'q3/predictions.csv',parse_dates=['time']).set_index('time')
    d=points[points.site=='C'].loc['2025-09-02']
    fig,ax=plt.subplots(figsize=(9,3))
    line(ax,d,['power_mw','ridge','forecast','full'],['实测','学生包岭回归','仅预报匹配','完整模型'],'功率（MW）','模拟数据本地时间')
    save(fig,'failure')
    cases=pd.read_csv(Q/'daily_cases.csv').query('cutoff<333')
    fig,ax=plt.subplots(figsize=(8.7,3))
    values=[]; positions=[]
    for i,site in enumerate(['A','B','C']):
        for j,m in enumerate(['history0','history7']):
            values.append(cases[cases.site==site][m]);positions.append(i*3+j)
    bp=ax.boxplot(values,positions=positions,widths=.6,patch_artist=True,medianprops={'color':'black'},
                  flierprops={'marker':'.','markersize':3,'markeredgecolor':'#555555'})
    for i,b in enumerate(bp['boxes']):b.set_facecolor(['#9ecae1','#fdae6b'][i%2])
    ax.set_xticks([.5,3.5,6.5],['A（240 天）','B（240 天）','C（240 天）'])
    ax.set_ylabel('日 nMAE（%）')
    ax.legend([bp['boxes'][0],bp['boxes'][1]],['仅预报匹配','完整模型'],frameon=False,ncol=2)
    ax.grid(axis='y',alpha=.2);save(fig,'station_box')
    sens=pd.read_csv(ROOT/'q3/sensitivity_summary.csv')
    ref=sens[sens.config=='reference'].iloc[0]
    fig,axes=plt.subplots(1,3,figsize=(10.2,2.8))
    for ax,key,label in zip(axes,['residual_weight','history_width_scale','template_power'],['残差比例 ρ','历史带宽倍率 m','模板指数 p']):
        other=[k for k in ['residual_weight','history_width_scale','template_power'] if k!=key]
        subset=sens[np.logical_and.reduce([np.isclose(sens[k],ref[k]) for k in other])].sort_values(key)
        # Discover existing summary columns explicitly below.
        for col,leg,colr in [('extended_nmae','原 90 例',COLORS[0]),('default_nmae','12 月原 12 例',COLORS[1])]:
            ax.plot(subset[key],subset[col],'o-',label=leg,color=colr,ms=3)
        ax.set_xlabel(label);ax.set_ylabel('nMAE（%）');ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8);save(fig,'sensitivity_plot')


if __name__=='__main__': main()
