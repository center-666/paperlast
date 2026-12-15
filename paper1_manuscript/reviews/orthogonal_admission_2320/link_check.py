"""Connect the paper's two-packet inequality with finite windows and observed link rates."""
import csv, json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.stats import ncx2
from orientation import load,plant,sv,save,dump,OUT
root=Path(__file__).resolve().parent
inp=root/'input'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def weights(ids,p):
    return np.prod(np.where(np.diff(ids,axis=1)%4==2,p,(1-p)/2),axis=1)/4
def eig(M):return np.linalg.eigvalsh(M)[...,0]
def main():
    data=load(); saved=np.load(inp/'detailed_observations.npz')
    meta=json.loads((inp/'paired_design.json').read_bytes())
    h=read(inp/'confirmation_health.csv');n=len(saved['calibration'])
    rank=int(np.ceil((n+1)*.95))
    cuts=np.sort(saved['calibration'],axis=0)[rank-1]
    assert [q['arm'] for q in h]==meta['order']
    assert np.array_equal(cuts,np.array([float(q['tau']) for q in h]))
    false=(saved['validation'][...,-1]>cuts).sum(0)
    assert false.tolist()==[int(q['false_paths']) for q in h]
    pair=np.load(inp/'history_pairs.npz')
    first=saved['first']
    assert np.array_equal((first<=3).mean(-1),pair['stats'][...,1])
    hit=(first<=3).mean((0,1))
    met=read(inp/'confirmation_metrics.csv')
    for r in met:
        a=meta['order'].index(r['arm']);w=meta['waves'].index(r['wave'])
        assert abs(float(r['hit3'])-hit[a,w].mean())<1e-12
        assert abs(float(r['mse60'])-saved['time_means'][:,a,w].mean())<1e-8
        np.testing.assert_allclose(saved['summaries'][:,a,w].mean(0),
                [float(r[k]) for k in ('early3','last30','after20','after_all','admitted_sq_per_edge_tick')],atol=2.e-11)
    starts=np.array(list(product(range(4),repeat=8)))
    ids=starts[(np.diff(starts,axis=1)!=0).all(1)]
    assert len(ids)==8748
    tags=data['rotation_book']; words=tags[ids]
    cert=read(OUT/'certificate.csv')
    t3=read(inp/'main13_DETECTION.csv')
    main_cuts=dict((x['method'],float(x['threshold'])) for x in t3)
    counter=np.zeros(3,int)
    arms=['F','U'];probs=[.45,1/3]
    link=[]; bounds=[];eq=[];derivs=[]; columns=[]
    for e in range(6):
        i,j,D,W,U,err=plant(data,e)
        c=float(sv(W[:,-2:]))
        counter+=(np.linalg.norm(data['attack_waveforms'][:,:3,e],axis=-1)>np.sqrt(2*main_cuts['Weighted'])/c).sum(1)
        F=[];smallest=1e10;floor=1e10;gap=1e10
        for l in range(7):
            P=np.stack([np.linalg.matrix_power(D,r) if r>=0 else np.zeros((2,2)) for r in range(-l,8-l)])
            X=W@(words@P).reshape(8748,16,2)
            M=X.swapaxes(-1,-2)@X
            B=words[:,l+1]@D-D@words[:,l]
            LB=B.swapaxes(-1,-2)@np.linalg.solve(U,B)
            floor=min(floor,float(eig(LB).min()))
            smallest=min(smallest,float(eig(M).min()))
            gap=min(gap,float(eig(M-LB).min()))
        assert gap>=-1.e-10
        kval=lambda wave:min(float(r['kappa_seven']) for r in cert if int(r['sender'])==j and r['wave']==wave)
        row=dict(edge=f'{j}->{i}',c=c,scalar=2*1.02**2/np.linalg.eigvalsh(U)[-1],matrix_bound=floor,
                 window=smallest,slack=gap,k_match=kval('positive'),k_alt=kval('alternating'))
        for a,label in enumerate(arms):
            for z,w in enumerate(['matched','alternate']):row[label+'_'+w]=hit[2+a,z,e]
        link.append(row)
        triples=np.unique(ids[:,:3],axis=0)
        P=np.array([np.linalg.matrix_power(D,r) for r in range(3)])
        E=sum(v.T@v for v in P)
        val,vec=np.linalg.eigh(E);N=(vec/np.sqrt(val))@vec.T
        X=W[:,-6:]@(tags[triples]@P).reshape(36,6,2)@N
        gram=X.swapaxes(1,2)@X
        d=[weights(triples,u)@gram.reshape(36,4) for u in (0,.5,1)]
        c2=2*(d[0]-2*d[1]+d[2]);c1=d[2]-d[0]-c2
        for p in (.1,1/3,.45):
            derivs.append(dict(edge=f'{j}->{i}',p=p,min_eigenvalue=eig((c1+2*p*c2).reshape(2,2))))
        for a,p in enumerate(probs):
            orig=main_cuts[('Weighted','Uniform')[a]]
            for group,tau in [('A',orig),('B',cuts[a+2])]:
                for d,deg in enumerate((0,-45,45)):
                    true=data['attack_waveforms'][d,:3,e]
                    V=(tags[triples]@true[...,None])[...,0].reshape(36,6)
                    power=ncx2.sf(tau,2,np.square(V@W[:,-6:].T).sum(1))
                    lower=weights(triples,p)@power
                    observed=(first[2*d:2*d+2,:,a+2,0,e]<=3).mean() if group=='B' else None
                    bounds.append(dict(study=group,edge=f'{j}->{i}',schedule=arms[a],direction=deg,third_lower=lower,by_three=observed))
    save('link_information.csv',link);save('link_power.csv',bounds);save('derivative.csv',derivs)
    assert min(q['min_eigenvalue'] for q in derivs)>0
    assert np.all(counter==[0,18,0])
    pot=np.load(inp/'main13_stats.npz')
    assert abs(pot['weighted_uniform_trial_difference'].mean()-float(t3[7]['overall'])+float(t3[6]['overall']))<1e-11
    vals={}
    for arm in arms:
        for group in ('A','B'):
            rows=[r for r in bounds if r['schedule']==arm and r['study']==group]
            v=np.mean([r['third_lower'] for r in rows])
            vals[arm+group]=dict(lower=v,by_three=hit[arms.index(arm)+2,0].mean() if group=='B' else float(t3[7-arms.index(arm)]['overall']))
    print('Powers',pot['powers'],vals)
    print('Laws',counter,'worst slack',min(q['slack'] for q in link),'derivative min',min(q['min_eigenvalue'] for q in derivs))
    print('bounds by edge',[[round(x[k],6) for k in ('c','matrix_bound','window','k_match','k_alt')] for x in link])
    cmin=min(q['c'] for q in link)
    for tau in (22.259072160911163,2*np.log(6*145*8/.05),cuts[2]):
        print('range',tau,[np.sqrt(tau)/(cmin*np.sin(np.deg2rad(t/2))) for t in (90,67.5)])
    dump('checks_link.json',dict(score_counts=6*7*2*24576,rank=rank,by_arm=vals,large_enough=counter.tolist(),
            case_count=6*7*8748,min_slack=min(q['slack'] for q in link),c_min=cmin))
if __name__=='__main__':main()
