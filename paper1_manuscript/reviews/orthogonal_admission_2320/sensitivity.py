"""Variance sensitivity of the normalized measurement-sharing reference. No history filter."""
from experiment_2320 import *
from scipy.linalg import null_space
def score(Y,M):
    S=np.zeros(Y.shape[:3])
    for k in range(5,150):
        W,O=START[min(k,8)]
        ix=slice(k-O.shape[1]+1,k+1)
        z=np.einsum('erld,bled->ber',W,Y[:,ix])
        V=M[:,ix].transpose(0,2,1,3,4)@O
        V=np.einsum('erld,beldc->belrc',W,V)[:,:,::-1].cumsum(2)
        # Gram-Schmidt with explicit handling of the zero response for the identity reference.
        a,b=V[...,0],V[...,1]
        norm=lambda v:np.sqrt(np.square(v).sum(-1,keepdims=True))
        unit=lambda v:v/np.where(norm(v)>1e-10,norm(v),np.inf)
        u=unit(a);v=unit(b-(u*b).sum(-1,keepdims=True)*u)
        proj=lambda y:np.einsum('belr,ber->bel',y,z)
        S[:,k]=(proj(u)**2+proj(v)**2).max(-1)
    return S
cfg=plan['variance_check']
def task(arg):
    group,lo,size=arg
    ix=range(lo,lo+size)
    x,y,u=replay.generate(max(0,group),ix,cfg['seed']+[group+2])
    z=np.stack([default_rng(SeedSequence(cfg['seed']+[group+2,i,771])).normal(size=(150,6,2)) for i in ix])
    xphys=prepare(x,y);out=[]
    base=y[:,:,edges[:,1]]
    if group>=0:
        onset=plan['scenes'][group][1]
        win=slice(onset,onset+60);early=slice(onset,onset+3)
    for a,s in enumerate(cfg['variances']):
        M=(2*np.eye(2)+s*z[...,None]*z[...,None,:])/np.sqrt(4+4*s+4*s*s)
        snapshot=base.copy()
        if group>=0:snapshot[:,win]+=np.einsum('bteij,tej->btei',M[:,win],test_wave(group,0))
        S=score(snapshot,M)
        if group==-2:
            out.append(S[:,5:].max((1,2)))
            continue
        alarm=S>thresholds[a]
        if group<0:
            e=filter_errors(xphys,snapshot,alarm[...,None])[:,20:,0].mean(1)
            out.append(np.stack([e,alarm[:,5:].any((1,2))],1))
        else:
            clean=score(base,M)>thresholds[a]
            errs=filter_errors(xphys,snapshot,alarm[...,None])[:,:,0]
            quiet=filter_errors(xphys,base,clean[...,None])[:,:,0]
            out.append(np.stack([quiet[:,early].mean(1),errs[:,early].mean(1),errs[:,win].mean(1),
                      alarm[:,early].any(1).mean(1)],1))
    return np.stack(out,1)
def main():
    global thresholds
    with ThreadPoolExecutor(max_workers=3) as pool:
        def group(k,n):return np.concatenate(list(pool.map(task,[(k,i,min(64,n-i)) for i in range(0,n,64)])))
        calibration=group(-2,cfg['health_cal'])
        rank=int(np.ceil(.95*(len(calibration)+1)))
        thresholds=np.sort(calibration,axis=0)[rank-1]
        print('Thresholds',thresholds,flush=True)
        healthy=group(-1,cfg['health_valid'])
        results=np.stack([group(i,cfg['per_cell']) for i in range(6)])
    np.savez_compressed(OUT/'variance_paths.npz',calibration=calibration,healthy=healthy,events=results)
    vals=results.mean((0,1));rows=[]
    for j,s in enumerate(cfg['variances']):
        u,v,mean,hit=vals[j]
        rows.append(dict(variance=s,threshold=thresholds[j],far=healthy[:,j,1].mean(),clean_mse=healthy[:,j,0].mean(),
                  early_clean_rmse=np.sqrt(u),early_event_rmse=np.sqrt(v),gap=np.sqrt(v)-np.sqrt(u),mse60=mean,detection=hit))
    print(rows)
    write('variance.csv',rows)
if __name__=='__main__':main()
