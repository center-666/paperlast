"""Secondary evaluation on existing confirmation paths, with the detector held fixed."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import os,io,json,csv
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'input'; OUT=ROOT/'tables'
def prepare():
    receipt=json.loads((SRC/'source_receipt.json').read_bytes())['packages']['confirmation']
    archive=Path(os.getenv('P1_CONFIRM',str(ROOT.parent/receipt['name'])))
    assert sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    with ZipFile(archive) as z:
        name=archive.stem+'/'
        fetch=lambda n:z.read(name+n)
        lock=json.loads(fetch('LOCK.json'))
        fields=lock['fields']
        assert [fields[j] for j in (1,6,13)]==['mse60','hit3','plain60']
        ns=lock['order']
        assert ns==['C6','P42','F','U','A10','Q0','T']
        streams=[]
        for scene in range(6):
            b=fetch(f'results/scene_{scene}.npz')
            with np.load(io.BytesIO(b)) as x:
                np.testing.assert_array_equal(x['id'],np.arange(lock['per_cell']))
                streams.append(x['stats'][...,[1,6,13,7,8]])
        with np.load(io.BytesIO(fetch('results/validation.npz'))) as a:health=a['health'][:,:,:2]
        for n in ('health.csv','primary.csv','metrics.csv','paired_far.csv','health_guard.csv','guard.json'):
            (SRC/('confirmation_'+n)).write_bytes(fetch('results/'+n))
        np.savez_compressed(SRC/'history_pairs.npz',stats=np.stack(streams),healthy=health,
                            arms=np.array(ns),seed=np.uint64(lock['bootstrap_seed']))
def check():
    with np.load(SRC/'history_pairs.npz') as z:
        x=z["stats"];arms=z["arms"];seed=int(z['seed']);health=z['healthy']
    assert x.shape==(6,4096,7,2,5) and health.shape==(32768,7,2)
    assert np.isfinite(x).all() and np.isfinite(health).all()
    shift=x[:,:,:,:,0]-x[:,:,:,:,2]
    assert np.max(abs(shift[:,:,5:]))==0
    rng=np.random.default_rng(np.random.SeedSequence([seed,1]))
    paths=shift.reshape(24576,-1)
    res=[]
    for i in range(0,10000,64):
        b=min(64,10000-i)
        ids=rng.integers(4096,size=(b*6,4096),dtype=np.int32)
        counts=np.bincount((ids+np.arange(b*6)[:,None]*4096).ravel(),minlength=b*24576).reshape(b,-1)
        res.append(counts@paths/24576)
    bs=np.vstack(res).reshape(10000,7,2)
    r=[];bygroup=[]
    for j,arm in enumerate(arms):
        for w,label in enumerate(['matched','alternating']):
            a=x[:,:,j,w]
            d=shift[:,:,j,w]
            mean=a.mean((0,1))
            ci=np.quantile(bs[:,j,w],[.025,.975])
            family=np.quantile(bs[:,j,w],[.025/14,1-.025/14])
            percentiles=np.quantile(a[:,:,0],[.95,.99,1])
            r.append(dict(arm=arm,wave=label,n=d.size,alarm_only=mean[2],with_history=mean[0],
                difference=d.mean(),lo=ci[0],hi=ci[1],all14_lo=family[0],all14_hi=family[1],
                relative=d.mean()/mean[2],hit3=mean[1],trigger_count=int(a[:,:,3].sum()),
                extra_count=int(a[:,:,4].sum()),edge_steps=d.size*360,
                improved=int(np.sum(d< -1e-12)),worse=int(np.sum(d>1e-12)),
                p95=percentiles[0],p99=percentiles[1],maximum=percentiles[2],
                alarm_only_p99=np.quantile(a[:,:,2],.99),alarm_only_max=a[:,:,2].max(),
                nominal_cost=health[:,j,0].mean()/health[:,j,1].mean()-1))
            for s in range(6):
                bygroup.append(dict(arm=arm,wave=label,scene=s,direction=(0,-45,45)[s//2],onset=(50,65)[s%2],
                     n=len(d[s]),alarm_only=a[s,:,2].mean(),with_history=a[s,:,0].mean(),
                     difference=d[s].mean(),extra=int(a[s,:,4].sum())))
    for name,table in [('history_comparison.csv',r),('history_cells.csv',bygroup)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,list(table[0]),lineterminator='\n')
            wr.writeheader();wr.writerows(table)
    print('Counterfactual comparisons using fixed decisions: same scores, thresholds, key stream, noise.')
    for x in r:
        if x["arm"] in ("F","U","A10","P42"):print(x["arm"],x["wave"],*[x[k] for k in ['alarm_only','with_history','difference','lo','hi','extra_count','improved','worse']])
if __name__=="__main__":
    if not (SRC/'history_pairs.npz').exists():prepare()
    check()
