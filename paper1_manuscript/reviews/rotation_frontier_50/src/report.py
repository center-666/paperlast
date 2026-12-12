"""Recompute tables and figures from compact records with paired stratification."""
import csv
import json
import numpy as np
from scipy.stats import binomtest
from control_model import HERE, SCENES, load, operators
from experiment import BOOTSTRAP, CORE, METRICS, order_statistic, write_json

BASE=HERE/'compact'
TABLES=HERE/'tables'
PACKETS=(1,2,3,4,8,12,60)
PRIMARY=(('U','B',1),('U','B',0),('U','T',1),('U','T',0))
SECONDARY=(('D','U'),('D','F'),('D','A10'),('D','Q0'),('R','D'),('F','A10'),('U','C4'),('U','I2'))


def read_npz(path):
    with np.load(path,allow_pickle=False) as archive:
        return {name:archive[name] for name in archive.files}


def write_csv(name,rows):
    with (TABLES/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        output=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        output.writeheader()
        output.writerows(rows)


def records(stage):
    folder=BASE/stage
    run=json.loads((folder/'RUN.json').read_bytes())
    thresholds=HERE/'THRESHOLDS.json' if stage=='confirm' else folder/'THRESHOLDS.json'
    cuts=json.loads(thresholds.read_bytes())['thresholds']
    names=run['configuration']['arms']
    cal=read_npz(folder/'calibration.npz')['maxima']
    val=read_npz(folder/'validation.npz')
    parts=[read_npz(folder/f'scene_{scene}.npz') for scene in range(6)]
    return names,np.array([cuts[n] for n in names]),cal,val,{k:np.stack([s[k] for s in parts]) for k in parts[0]}


def summary(stage,names,cuts,validation,data):
    far=[]
    for j,arm in enumerate(names):
        maxima=validation['maxima'][:,j]
        count=int((maxima>cuts[j]).sum())
        interval=binomtest(count,len(maxima)).proportion_ci()
        far.append(dict(arm=arm,threshold=cuts[j],false_alarms=count,validation_trials=len(maxima),
                        far=count/len(maxima),far_lower=interval.low,far_upper=interval.high,
                        healthy_mse=validation['healthy_mse'][:,j].mean()))
    write_csv(stage+'_health',far)
    rows=[]
    for j,arm in enumerate(names):
        for sign in range(2):
            for cell in ('all','angle_0','angle_-45','angle_45',*range(6)):
                if cell=='all':
                    ix=np.arange(6)
                elif isinstance(cell,str):
                    ix=np.array([k for k,(a,_) in enumerate(SCENES) if a==int(cell[6:])])
                else:
                    ix=np.array([cell])
                first=data['first'][ix,:,j,sign]
                mse=data['mse'][ix,:,j,sign]
                early=first<=3
                onset_rows=ix[ix%2==0]
                rows.append(dict(arm=arm,waveform='plus' if sign==0 else 'minus',cell=cell,
                                 physical_trials=early.shape[0]*early.shape[1],edge_trials=early.size,
                                 early_count=int(early.sum()),**{f'detect_{t}':(first<=t).mean() for t in PACKETS},
                                 wait_right_censored_60=np.minimum(first,60).mean(),
                                 any_link3=early.any(-1).mean(),all_links3=early.all(-1).mean(),
                                 **dict(zip(METRICS[:-1],mse[...,:-1].mean((0,1)))),
                                 onset_k52=(data['mse'][onset_rows,:,j,sign,4].mean() if len(onset_rows) else ''),
                                 attack_p95=np.quantile(mse[...,1],.95),attack_p99=np.quantile(mse[...,1],.99),
                                 attack_max=mse[...,1].max(),mean_cell_p99=np.quantile(mse[...,1],.99,axis=1).mean(),
                                 first_score=data['score_phases'][ix,:,j,sign,0].mean(),
                                 interior_score=data['score_phases'][ix,:,j,sign,1].mean(),
                                 first_clean_score=data['score_phases'][ix,:,j,sign,2].mean()))
    write_csv(stage+'_metrics',rows)
    write_csv(stage+'_unprotected',[dict(waveform=sign,
                **dict(zip(METRICS[:-1],data['unprotected'][:,:,k,:-1].mean((0,1)))),
                attack_p95=np.quantile(data['unprotected'][:,:,k,1],.95),
                attack_p99=np.quantile(data['unprotected'][:,:,k,1],.99),attack_max=data['unprotected'][:,:,k,1].max())
                for k,sign in enumerate(('plus','minus'))])
    return far,rows


def bounds(draws, level=.95):
    return np.quantile(draws,[(1-level)/2,(1+level)/2],axis=0)


def strata(values):
    values=np.asarray(values)
    n=values.shape[1]
    rng=np.random.default_rng(BOOTSTRAP)
    draws=np.empty((10000,*values.shape[2:]))
    for first in range(0,len(draws),100):
        ids=rng.integers(n,size=(100,values.shape[0],n))
        draws[first:first+100]=values[np.arange(values.shape[0])[None,:,None],ids].mean((1,2))
    return draws


def contrasts(names,data):
    hit=(data['first']<=3).mean(-1)
    mse=data['mse']
    rows=[]
    for a,b,sign in PRIMARY:
        ix,jx=names.index(a),names.index(b)
        d=hit[:,:,ix,sign]-hit[:,:,jx,sign]
        for angle in ('all',0,-45,45):
            ids=np.arange(6) if angle=='all' else [k for k,(a,_) in enumerate(SCENES) if a==angle]
            d1=d[ids]
            draws=strata(d1)
            low,high=bounds(draws)
            family=bounds(draws,.9875) if angle=='all' else ('','')
            rows.append(dict(arm=a,reference=b,waveform=('plus','minus')[sign],angle=angle,
                             difference=d1.mean(),count_difference=int(np.rint(d1.sum()*6)),
                             edge_trials=d1.size*6,low95=low,high95=high,
                             low98_75=family[0],high98_75=family[1]))
    write_csv('primary_contrasts',rows)
    followup=[]
    for a,b in (('U','B'),('U','T'),*SECONDARY):
        i,j=names.index(a),names.index(b)
        d=hit[:,:,i]-hit[:,:,j]
        draws=strata(d)
        delta_diff=d[...,1]-d[...,0]
        did=bounds(draws[:,1]-draws[:,0])
        followup.append(dict(arm=a,reference=b,metric='difference_in_differences',waveform='minus_minus_plus',
                             difference=delta_diff.mean(),low95=did[0],high95=did[1]))
        # Resample both methods on the same paths before taking each minimum.
        joint=np.stack((hit[:,:,i],hit[:,:,j]),axis=2)
        # Four simultaneous marginal intervals enclose both methods on both waveforms.
        lo,hi=bounds(strata(joint),1-.05/4)
        minimum_ci=(lo[0].min()-hi[1].min(),hi[0].min()-lo[1].min())
        followup.append(dict(arm=a,reference=b,metric='minimum_of_waveform_rates',waveform='both',
                             difference=hit[:,:,i].mean((0,1)).min()-hit[:,:,j].mean((0,1)).min(),
                             low95=minimum_ci[0],high95=minimum_ci[1]))
        for sign in range(2):
            values=np.column_stack((d[:,:,sign].ravel(),(mse[:,:,i,sign,:4]-mse[:,:,j,sign,:4]).reshape(-1,4)))
            interval=bounds(strata(values.reshape(*d.shape[:2],5)))
            for k,name in enumerate(('detect_3',*METRICS[:4])):
                followup.append(dict(arm=a,reference=b,metric=name,waveform=('plus','minus')[sign],
                                     difference=values[:,k].mean(),low95=interval[0,k],high95=interval[1,k]))
    write_csv('secondary_contrasts',followup)
    return rows


def calibration_uncertainty(names,cal,data):
    indexes=[names.index(a) for a in CORE]
    rng=np.random.default_rng(BOOTSTRAP+2)
    size=data['early_max'].shape[1]
    score=data['early_max'][:,:,indexes]
    _,rank=order_statistic(cal)
    rates=np.empty((2000,len(CORE),2))
    cut_draws=np.empty((2000,len(CORE)))
    for start in range(0,2000,20):
        cal_indices=rng.integers(len(cal),size=(20,len(cal)))
        cuts=np.partition(cal[cal_indices][:,:,indexes],rank-1,axis=1)[:,rank-1]
        sampled=rng.integers(size,size=(20,6,size))
        newscore=score[np.arange(6)[None,:,None],sampled]
        cut_draws[start:start+20]=cuts
        rates[start:start+20]=(newscore>cuts[:,None,None,:,None,None]).mean((1,2,5))
    rows=[]
    cut_intervals=bounds(cut_draws)
    for i,name in enumerate(CORE):
        for sign in range(2):
            low,high=bounds(rates[:,i,sign])
            rows.append(dict(arm=name,waveform=('plus','minus')[sign],rate_low95=low,rate_high95=high,
                             threshold_low95=cut_intervals[0,i],threshold_high95=cut_intervals[1,i],draws=2000))
    write_csv('calibration_uncertainty',rows)
    write_csv('calibration_uncertainty_contrasts',[
        dict(arm=a,reference=b,waveform=('plus','minus')[s],
             low95=bounds(rates[:,CORE.index(a),s]-rates[:,CORE.index(b),s])[0],
             high95=bounds(rates[:,CORE.index(a),s]-rates[:,CORE.index(b),s])[1],draws=2000)
        for a,b,s in PRIMARY])


def sensitivity_tables():
    groups=[]
    for folder in sorted((BASE/'sensitivity').glob('L*')):
        if not all((folder/f'scene_{k}.npz').exists() for k in range(6)):
            continue
        width=int(folder.name.split('_')[0][1:])
        thresholds=json.loads((folder.parent/f'L{width}_original/THRESHOLDS.json').read_bytes())['thresholds']
        val=read_npz(folder.parent/f'L{width}_original/validation.npz')['maxima']
        for scene,(angle,onset) in enumerate(SCENES):
            d=read_npz(folder/f'scene_{scene}.npz')
            for j,arm in enumerate(CORE):
                count=int((val[:,j]>thresholds[arm]).sum())
                far=binomtest(count,len(val)).proportion_ci()
                for sign in range(2):
                    first=d['first'][:,j,sign]
                    w=operators(width)[width,0][0][:,-1]
                    lambdas=np.linalg.eigvalsh(w.transpose(0,2,1)@w)[:,0]
                    groups.append(dict(group=folder.name,scene=scene,angle=angle,onset=onset,arm=arm,
                                       waveform=('plus','minus')[sign],threshold=thresholds[arm],
                                       false_alarm_count=count,validation_trials=len(val),far_low=far.low,far_high=far.high,
                                       min_J_rank=min(np.linalg.matrix_rank(v) for v in w),minimum_lambda=lambdas.min(),
                                       maximum_lambda=lambdas.max(),trials=len(first),
                                       **{f'detect_{t}':(first<=t).mean() for t in PACKETS},
                                       **dict(zip(METRICS[:4],d['mse'][:,j,sign,:4].mean(0)))))
    if groups:
        write_csv('sensitivity',groups)
    file=BASE/'sensitivity/CV/position_only.npz'
    if file.exists():
        d=read_npz(file)
        write_csv('cv_position_only',[dict(arm=a,case=c,waveform=('plus','minus')[s],
                  threshold=d['threshold'][i],far=(d['validation'][:,i]>d['threshold'][i]).mean(),
                  trials=len(d['attacked'][c]),detect_3=d['attacked'][c,:,i,s,0].mean(),
                  detect_12=d['attacked'][c,:,i,s,1].mean())
                  for i,a in enumerate(CORE) for c in range(3) for s in range(2)])


def observed_thresholds(names,cuts,data):
    from geometry import graph_C
    from theory_audit import schemes
    model=load()
    axis=np.arange(4)*np.pi/2
    tri,transition=schemes()['T_uniform']
    params=json.loads((HERE/'CONFIRM_LOCK.json').read_bytes())['p']
    rows=[]
    for arm,cut in zip(names,cuts):
        j=names.index(arm)
        for e,(receiver,sender) in enumerate(model.links):
            J=model.legacy_operators[8,0][0][e,-1]
            lam=np.linalg.eigvalsh(J.T@J)[0]
            radius=np.sqrt(cut/lam)/np.linalg.norm(model.attack_waveforms[:,:,e],axis=-1)
            for group,angle in enumerate((0,-45,45)):
                r=radius[group]
                if arm in params:
                    p=params[arm]
                    size=np.where(r>=1,1.,np.where(r>=np.sqrt(.5),(1+p)/2,max(p,(1-p)/2)))
                elif arm=='T':
                    size=np.array([graph_C(tri,transition,value) for value in r])
                elif arm=='I2':
                    size=np.where(r>=1,1.,.5)
                else:
                    size=np.ones(60)
                lower=1-np.cumprod(size)
                for k in range(60):
                    for sign in range(2):
                        empirical=(data['first'][group*2:group*2+2,:,j,sign,e]<=k+1).mean()
                        rows.append(dict(arm=arm,receiver=receiver,sender=sender,angle=angle,packet=k+1,
                                         waveform=('plus','minus')[sign],threshold=cut,lambda_min=lam,
                                         radius=r[k],miss_upper=size[k],cumulative_detect_lower=lower[k],empirical=empirical))
    write_csv('confirmed_edge_bounds',rows)
    return rows


def run(cache,workers,batch):
    names,cuts,cal,val,data=records('confirm')
    names_dev,cuts_dev,_,val_dev,data_dev=records('development')
    summary('development',names_dev,cuts_dev,val_dev,data_dev)
    far,main=summary('confirm',names,cuts,val,data)
    main=[row for row in main if row['cell']=='all']
    main_ci=contrasts(names,data)
    calibration_uncertainty(names,cal,data)
    edge=observed_thresholds(names,cuts,data)
    sensitivity_tables()
    from projection_audit import run as projection_checks
    projection_checks()
    from historical_audit import run as historical_checks
    historical_checks()
    index={name:i for i,name in enumerate(names)}
    health={row['arm']:row for row in far}
    rows=[]
    for arm in names:
        j=index[arm]
        for sign,wave in enumerate(('plus','minus')):
            selected=next(r for r in main if r['arm']==arm and r['waveform']==wave)
            rows.append(dict(arm=arm,waveform=wave,threshold=cuts[j],far=health[arm]['far'],
                             far_lower95=health[arm]['far_lower'],far_upper95=health[arm]['far_upper'],
                             detect_packet1=selected['detect_1'],detect_packet2=selected['detect_2'],
                             detect_packet3=selected['detect_3'],mean_early3=selected['early3'],
                             mean_attack60=selected['attack60'],p95_attack60=selected['attack_p95'],
                             p99_attack60=selected['attack_p99'],max_trial_mean_attack60=selected['attack_max'],
                             mean_recovery=selected['recovery'],mean_healthy=health[arm]['healthy_mse']))
    write_csv('MAIN_TABLE',rows)
    from presentation import produce
    produce(far,main,[row for row in main_ci if row['angle']=='all'],edge)
