"""Reconstruct the fixed 2320 test paths. Aggregate samples only after checking per-path agreement."""
from pathlib import Path
import os,sys,hashlib,json,csv
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
HISTORY=ROOT.parent/'evidence' if (ROOT.parent/'evidence').exists() else ROOT.parent/'orthogonal_admission_2320'
sys.path.insert(0,str(HISTORY))
import experiment_2320 as frozen
from replay import plant,generate,edges,innovations
from admission import cuts,plan,word_order
def settings():
    raw=(ROOT/'design.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='196633847768bc188bae47c457e596fcd02787ed5c526918705d071dd00bd459'
    return json.loads(raw)
def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def dump(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def bank():
    words=word_order()[1]
    keys=plant['rotation_book'][words]
    maps=[]
    for e,(_,j) in enumerate(edges):
        H=plant['H'][j];D=H@plant['A']@np.linalg.inv(H)
        X=plant['time_blocks_8_0'][e]@(keys@np.stack([np.linalg.matrix_power(D,k) for k in range(-7,1)]))
        maps.append(np.linalg.qr(X[:,::-1].cumsum(1),mode='reduced')[0])
    return np.stack(maps)
def errors(x,y,Y,block):
    fixed,local,_=frozen.prepare(x,y)
    masks=block.transpose(0,1,3,2).astype(np.int16)@frozen.powers
    trials,T,n=masks.shape
    state=np.zeros((trials,n,len(frozen.nodes),2));sq=np.zeros((trials,T,n,len(frozen.nodes)))
    for k in range(1,T):
        m=masks[:,k]
        aggregate=fixed[:,k,None]+np.einsum('ie,bea,bej->baij',frozen.route,~block[:,k],Y[:,k])
        state=(frozen.F[m]@state[...,None]+frozen.K[m]@local[:,k,None,:,:,None]+frozen.G[m]@aggregate[...,None])[...,0]
        sq[:,k]=np.square(state-x[:,k,None,None]).sum(-1)
    return sq
def simulate(job):
    s,lo=job;n=32;on=plan['scenes'][s][1];ev=slice(on,on+60);frame=on+relative
    x,y,u=generate(s,range(lo,lo+n),plan['prefix']+[0])
    result=np.empty((n,3,2,len(selected),3))
    group=[];sample=[]
    for a,(arm,prob) in enumerate(plan['schedules'].items()):
        key,idx=frozen.keyset(u,prob)
        censored=np.zeros((n,150,6,len(selected)),bool)
        censored[:,8:]=~decisions[arm][np.arange(6),idx][:,:,:,selected]
        for w in (0,1):
            Y=y[:,:,edges[:,1]].copy()
            Y[:,ev]+=np.einsum('bteij,tej->btei',key[:,ev],frozen.test_wave(s,w))
            S=frozen.fixed_scores(Y,key,idx,projections)
            alarm=S>cuts[arm];blocked=censored|alarm[...,None]
            if a==0 and w==1:
                blocked=np.concatenate((blocked,np.zeros_like(blocked[...,:1])),axis=-1)
            sq=errors(x,y,Y,blocked);err=sq.mean(-1)
            obs=expected[s,lo:lo+n,a,w][:,selected]
            np.testing.assert_allclose(err[:,ev,:len(selected)].mean(1),obs[:,:,0],atol=2e-9,rtol=2e-10)
            np.testing.assert_allclose(alarm[:,on:on+3].any(1).mean(1),obs[:,0,3],atol=1e-12)
            result[:,a,w]=np.stack([err[:,on:on+3,:len(selected)].mean(1),err[:,on+30:on+60,:len(selected)].mean(1),err[:,ev,:len(selected)].mean(1)],-1)
            if a==0 and w==1:
                own=sq[:,frame,:,:][:,:,[len(selected),0,1],node]
                count=(censored[:,frame,e0,1]&~alarm[:,frame,e0])
                group=np.column_stack([S[:,frame,e0].sum(0),own.sum(0),count.sum(0),alarm[:,frame,e0].sum(0)])
                if lo==0:
                    for mode in [0,1,len(selected)]:
                        ref=innovations(x[:1],y[:1],Y[:1],blocked[:1,:,:,mode])
                        np.testing.assert_allclose(ref[:,frame],err[:1,frame,mode],atol=5e-8,rtol=1e-8)
                if s==0 and lo<=chosen<lo+n:
                    j=chosen-lo
                    sample=np.column_stack([S[j,frame,e0],np.sqrt(own[j]),count[j],alarm[j,frame,e0]])
    return result,group,sample
def main():
    global selected,expected,projections,decisions,chosen,relative,node,e0
    spec=settings()['paired']
    selected=[0,2,5,3]
    with np.load(HISTORY/'tables/new_paths.npz') as f:
        expected=f['events'];healthy=f['healthy']
    assert expected.shape[:2]==(6,512)
    assert np.prod(expected.shape[:2])==spec['n']
    node=np.where(plant['receiver_ids']==0)[0].item()
    e0=np.where((edges==[0,1]).all(1))[0].item()
    relative=np.arange(spec['relative_start'],spec['relative_end']+1)
    chosen=int(np.argmax(expected[0,:,0,1,0,0]-expected[0,:,0,1,2,0]))
    with np.load(HISTORY/'tables/admission_lookup.npz') as z:
        decisions={k:z[k] for k in plan['schedules']}
    projections=bank();start=perf_counter()
    summaries=[];series=[];sample=None
    with ThreadPoolExecutor(4) as pool:
        for cell in range(6):
            acc=[]
            for res,g,d in pool.map(simulate,[(cell,i) for i in range(0,512,32)]):
                series.append(g);acc.append(res)
                if len(d):sample=d
            summaries.append(np.concatenate(acc));print('Checked group',cell,round(perf_counter()-start,1),flush=True)
    x=np.stack(summaries)
    out=[]
    for a,arm in enumerate(['W4','U4','A10']):
        for pos,(name,r) in enumerate(zip(['alarm','quarter','10000','1000'],selected)):
            row=dict(schedule=arm,gate=name,healthy=healthy[:,a,0,r,0].mean(),
                     cost=100*(healthy[:,a,0,r,0].mean()/healthy[:,a,0,0,0].mean()-1))
            for w,wstr in enumerate(['matched','alternating']):
                xx=x[:,:,a,w,pos]
                row.update({wstr+'_d3':100*expected[:,:,a,w,r,3].mean(),wstr+'_first3':xx[...,0].mean(),
                wstr+'_last30':xx[...,1].mean(),wstr+'_mse':xx[...,2].mean(),wstr+'_p99':np.quantile(xx[...,2],.99)})
            out.append(row)
    save('matched_comparison.csv',out)
    q=np.sum(series,axis=0)/spec['n'];q[:,1:4]=np.sqrt(q[:,1:4])
    for name,data in [('mean',q),('illustrative',sample)]:
        assert data.shape==(len(relative),6)
        save(name+'_trace.csv',[dict(relative=int(k),score=v[0],ungated=v[1],alarm=v[2],history=v[3],extra=v[4],alarm_fraction=v[5],threshold=cuts['F']) for k,v in zip(relative,data)])
    dump('traces.json',dict(reference='design_v1',path_n=spec['n'],score_edge='1->0',receiver=0,
            illustrative_cell=0,illustrative_trial=chosen,threshold=cuts['F'],time_range=[int(relative[0]),int(relative[-1])],
            error_metric='root of mean squared Euclidean norm across all 3072 paths',
            path_means_checked=6*512*3*2*len(selected),
            deviation=float(np.max(abs(x[...,2]-expected[:,:,:,:2,selected,0])))))
    print(out[1],flush=True)
if __name__=='__main__':main()
