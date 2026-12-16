"""Build paired comparisons from frozen inputs and the aligned replay."""
import csv,math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'evidence' if (ROOT.parent/'evidence').is_dir() else ROOT.parent/'orthogonal_admission_2320'
PAPER=ROOT.parent/'candidate' if (ROOT.parent/'candidate').is_dir() else ROOT.parents[1]
TABLE=PAPER/'tables'
def read(q):
    with q.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def fmt(x,n=4,mult=1):
    return f'{float(x)*mult:.{n}f}'
def store(name,rows):
    (TABLE/(name+'.tex')).write_text('\n'.join(' & '.join(line)+r'\\' for line in rows)+'\n',encoding='utf8',newline='\n')
def produce():
    detection=read(OLD/'input/main13_DETECTION.csv')
    fusion=read(OLD/'input/main13_FUSION.csv')
    names={'Passive':'Passive parity','Haar':'Haar rotation','Diagonal':'Diagonal signs','Periodic':'Periodic cycle','Fibonacci':r'Fibonacci~\cite{baldoni2021fibonacci}','IID':'Independent axial','Uniform':r'\Ufour','Weighted':r'\Wfour','Zhou':r'Zhou et al.~\cite{zhou2023watermarking} (adapted)','Saturation':r'Saturation~\cite{he2022secure} (adapted)','Unprotected':'No protection'}
    items=[]
    for f in fusion:
        key=f['method']
        ref=next((r for r in detection if r['method']==key),None)
        det=[fmt(ref[x],2,100) for x in ['far','zero','minus45','plus45','overall']] if ref else ['--']*5
        items.append([names[key]]+det+[fmt(f[x],4 if float(f[x])<10 else 2) for x in ('attack_mean','recovery')])
    store('matched21',items)
    hist={r['arm']:r for r in read(OLD/'tables/same_alarm.csv')}
    tm={r['arm']:r for r in read(OLD/'tables/history_comparison.csv') if r['wave']=='alternating'}
    tags={'F':r'\Wfour','P42':r'\Pforty','U':r'\Ufour','A10':r'\Aten','Q0':r'\Qzero','T':r'\Uthree'}
    items=[]
    for arm,label in tags.items():
        r=hist[arm];p=tm[arm];c=float(r['nominal_pct'])
        items.append([label,fmt(r['matched_d3'],2,100),fmt(r['alternating_d3'],2,100),fmt(r['matched_original'],6),fmt(r['matched'],6),
                       fmt(r['alternating_original'],6),fmt(r['alternating'],6),fmt(p['alarm_only_p99'],3),fmt(r['alternating_p99'],3),
                       r'$<0.00001$' if 0<c<.00001 else fmt(c,4)])
    store('history21',items)
    obs=read(ROOT/'results/regional.csv')
    store('regional21',[[tag]+[fmt(x[k],5) for x in obs]+[fmt(obs[0][k+'_component3'],5)] for k,tag in [('always','Always use'),('exclude','Always exclude'),('alarm','Alarm only'),('history','With history')]])
    controls=read(ROOT/'results/matched_comparison.csv')
    labels={'W4':r'\Wfour','U4':r'\Ufour','A10':r'\Aten'}
    items=[]
    for x in controls:
        gate={'alarm':'Alarm','quarter':'Quarter-turn','10000':'10,000','1000':'1,000'}[x['gate']]
        items.append([labels[x['schedule']],gate,fmt(x['matched_d3'],2),fmt(x['matched_first3'],5),fmt(x['alternating_d3'],2),fmt(x['alternating_first3'],5),
        fmt(x['alternating_last30'],5),fmt(x['alternating_mse'],5),fmt(x['alternating_p99'],4),fmt(x['cost'],4)])
    store('comparison21',items)
    print('Tables:',len(fusion),len(hist)-1,len(obs),len(controls))
if __name__=='__main__':produce()
