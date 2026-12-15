"""Secondary summaries from the two archived trial sets. Retain the identity of every batch."""
from pathlib import Path
import json,hashlib,sys,csv,os
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parent
IN=ROOT/'input'
OUT=ROOT/'tables'
def write(name,rr):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(rr[0]),lineterminator="\n")
        w.writeheader();w.writerows(rr)
def main():
    r=json.loads((IN/'source_receipt.json').read_text(encoding='utf8'))
    with np.load(IN/'history_pairs.npz') as z:
        x=z['stats'];health=z['healthy'];arms=list(z['arms'])
    assert arms==['C6','P42','F','U','A10','Q0','T']
    hs=list(csv.DictReader((IN/'confirmation_health.csv').open(encoding='utf-8-sig')))
    key=lambda a,w:next(q for q in csv.DictReader((OUT/'history_comparison.csv').open(encoding='utf-8-sig')) if q['arm']==a and q['wave']==w)
    summary=[];records=[]
    for j,a in enumerate(arms):
        h=hs[j]; n=len(health);y=health[:,j]
        assert n==int(h['n'])==32768
        k=int(h['false_paths']);f=k/n
        assert f==r['packages']['confirmation']['FAR'][a]
        assert abs((y[:,0].mean()/y[:,1].mean()-1)-float(h['relative']))<1.e-12
        z=x[:,:,j]
        width=np.quantile(z[...,0],[.99],axis=(0,1))[0]
        label=dict(arm=a,far=f,far_lo=beta.ppf(.025,k,n+1-k),far_hi=beta.ppf(.975,k+1,n-k),
                   healthy=y[:,0].mean(),healthy_base=y[:,1].mean(),nominal_pct=100*float(h['relative']),
                   nominal_lo_pct=100*float(h['relative_lo']),nominal_hi_pct=100*float(h['relative_hi']))
        for v,nm in enumerate(('matched','alternating')):
            z0=z[:,:,v]
            row=key(a,nm)
            assert abs(float(row['with_history'])-z0[...,0].mean())<1e-12
            label[nm]=z0[...,0].mean()
            label[nm+'_original']=z0[...,2].mean()
            label[nm+'_p99']=width[v]
            label[nm+'_d3']=z0[...,1].mean()
            label[nm+'_gain_pct']=100*(1-label[nm]/label[nm+'_original'])
            for s in range(6):
                records.append(dict(arm=a,wave=nm,scene=s,paths=4096,mean=z0[s,:,0].mean(),
                           original=z0[s,:,2].mean(),extra=int(z0[s,:,4].sum()),d3=z0[s,:,1].mean()))
        summary.append(label)
    write('same_alarm.csv',summary)
    write('same_alarm_scenes.csv',records)
    print([(str(r['arm']),round(r['alternating_gain_pct'],5),round(r['nominal_pct'],6),round(r['alternating_original'],6),round(r['alternating'],6)) for r in summary])
    for a in ('F','U','A10'):
        print('Alternating',key(a,'alternating'))
if __name__=='__main__':main()
