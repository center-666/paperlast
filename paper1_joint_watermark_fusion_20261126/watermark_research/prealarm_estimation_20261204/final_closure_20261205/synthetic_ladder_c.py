"""Single-edge C-ladder GLRT diagnostic with explicitly stated W5-derived noise."""
import csv
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"directional_fusion"))
import projection
import numpy as np
from scipy.stats import chi2
from scipy.linalg import cholesky

rec=projection.rec
R0=rec.book.copy()
S=np.array([[np.cos(np.pi/4),-np.sin(np.pi/4)],[np.sin(np.pi/4),np.cos(np.pi/4)]])
BOOKS={"axial":R0,"rot45":np.einsum("ab,sbc->sac",S,R0)}
P_OP=rec.dev.COMMON_OPPOSITE
EDGE=0
H0=rec.model.H[rec.senders[EDGE]]
Q0=H0@rec.model.Q@H0.T
R=rec.R[EDGE]
N=4096

def build_geom(t,book):
    D=np.diag([1.,t])
    z=np.zeros((8,10))
    for r in range(4):
        z[2*r:2*r+2,2*r:2*r+2]=-D
        z[2*r:2*r+2,2*r+2:2*r+4]=np.eye(2)
    from types import SimpleNamespace
    model=SimpleNamespace(A=D,H=np.eye(2)[None],Q=Q0,R=R[None],Z=z[None],links=np.array([[0,0]]))
    from matched_glrt import raw_report_covariance,residual_overlap_map,sender_template_maps
    mapping=residual_overlap_map(z,8)
    raw_cov=raw_report_covariance(model,0,8)
    residual_cov=mapping@raw_cov@mapping.T
    eig,vec=np.linalg.eigh((residual_cov+residual_cov.T)/2)
    keep=eig>eig[-1]*1e-12
    assert keep.sum()==14
    W=(vec[:,keep]/np.sqrt(eig[keep])).T@mapping
    geom=SimpleNamespace(whitening_map=W,whitened_covariance_error=float(
        np.max(np.abs(W@raw_cov@W.T-np.eye(14)))))
    # Candidate designs for one 8-key word.
    def projectors(codes):
        mat=book[np.asarray(codes)][None]
        raw=sender_template_maps(model,0,mat)[0]
        white=np.stack([geom.whitening_map@raw[l] for l in range(8)])
        out=[]
        for x in white:
            u,s,_=np.linalg.svd(x,full_matrices=False)
            rank=np.count_nonzero(s>s[0]*1e-10)
            out.append(u[:,:rank]@u[:,:rank].T)
        return np.asarray(out),white
    return D,geom,projectors

def sample_words(rng,n):
    codes=np.empty((n,8),dtype=np.int8)
    codes[:,0]=rng.integers(4,size=n)
    for k in range(1,8):
        u=rng.random(n)
        prev=codes[:,k-1]
        side=((prev+1)%4);opp=(prev+2)%4;side2=(prev+3)%4
        codes[:,k]=np.where(u<P_OP,opp,np.where(u<(P_OP+(1-P_OP)/2),side,side2))
    return codes

def weakest_vector(project,book,t):
    words=np.asarray([w for w in itertools.product(range(4),repeat=3)
                      if w[0]!=w[1] and w[1]!=w[2]])
    weights=[]
    for w in words:
        a,b,c=w
        def trans(prev,nxt):
            d=(nxt-prev)%4
            return 0 if d==0 else P_OP if d==2 else (1-P_OP)/2
        weights.append(.25*trans(a,b)*trans(b,c))
    info=np.zeros((2,2))
    for w,wt in zip(words,weights):
        codes=np.array([0,1,2,3,0,*w],dtype=int)
        _,white=project(codes)
        x=white[5]
        info+=wt*(x.T@x)
    val,vec=np.linalg.eigh(info)
    return vec[:,0],float(val[0])

def template_mse(project):
    words=np.asarray([w for w in itertools.product(range(4),repeat=3)
                      if w[0]!=w[1] and w[1]!=w[2]])
    weights=[]
    for w in words:
        def trans(prev,nxt):
            d=(nxt-prev)%4
            return 0 if d==0 else P_OP if d==2 else (1-P_OP)/2
        weights.append(.25*trans(w[0],w[1])*trans(w[1],w[2]))
    weights=np.asarray(weights);weights/=weights.sum()
    trace=[];worstvar=[];eigmins=[]
    for word in words:
        codes=np.array([0,1,2,3,0,*word],dtype=int)
        X=project(codes)[1][5]
        info=X.T@X
        eigen=np.linalg.eigvalsh(info)
        cov=np.linalg.inv(info)
        trace.append(np.trace(cov));worstvar.append(eigen[0]**-1);eigmins.append(eigen[0])
    trace=np.asarray(trace);worstvar=np.asarray(worstvar);eigmins=np.asarray(eigmins)
    return dict(true_template_parameter_mse_mean=float(weights@trace),
                true_template_worst_direction_mse_mean=float(weights@worstvar),
                true_template_mse_worst_word=float(trace.max()),
                true_template_lambda_min_worst=float(eigmins.min()))

def scores_for(codes,noise,attack_v,project):
    scores=np.empty(len(codes))
    cache={}
    for i,word in enumerate(codes):
        key=bytes(word)
        if key not in cache:cache[key]=project(word)[0]
        P=cache[key]
        z=noise[i]
        if attack_v is not None:
            z=z+project(word)[1][5]@attack_v
        scores[i]=max(float(z@p@z) for p in P)
    return scores

def main():
    rows=[]; hits={}
    rng=np.random.default_rng(np.random.SeedSequence([20261205,91,731]))
    healthy_codes=sample_words(rng,N);test_codes=sample_words(rng,N)
    healthy_noise=rng.standard_normal((N,14));test_noise=rng.standard_normal((N,14))
    for t in (3.,3+2*np.sqrt(2)):
        for name,book in BOOKS.items():
            D,geom,project=build_geom(t,book)
            v,info=weakest_vector(project,book,t)
            param_mse=template_mse(project)
            # Tilted singular null direction for the critical anisotropy is also tested.
            side_null=np.array([np.cos(np.pi/8),-np.sin(np.pi/8)])
            directions={"weak_mean_information":v,"near45_side_null":side_null}
            train=scores_for(healthy_codes,healthy_noise,None,project)
            tau=float(np.quantile(train,.95,method="higher"))
            heldout_healthy=scores_for(test_codes,test_noise,None,project)
            health_fwer=float(np.mean(heldout_healthy>tau))
            for label,direction in directions.items():
                attacked=scores_for(test_codes,test_noise,direction,project)
                hit=attacked>tau
                hits[(t,label,name)]=hit
                rows.append(dict(t=t,codebook=name,metric=label,paths=N,
                    alarm_threshold=tau,healthy_FWER_train=float(np.mean(train>tau)),
                    healthy_FWER_heldout=health_fwer,
                    early3_scan_detection=float(hit.mean()),
                    paired_difference_lo="",paired_difference_hi="",
                    mean_information_eigenvalue=info,direction_x=float(direction[0]),
                    direction_y=float(direction[1]),H="I",
                    Q_output_fro=float(np.linalg.norm(Q0,"fro")),
                    R_fro=float(np.linalg.norm(R,"fro")),
                    noise_basis="8-report full-parity whitening from H=I, Q=H_W5 Q H_W5', R=W5 edge 0",
                    estimator_MSE="exact third-report true-template GLS parameter covariance; state MSE not defined",
                    **param_mse))
        for label in directions:
            a=hits[(t,label,"axial")].astype(float)
            b=hits[(t,label,"rot45")].astype(float)
            delta=b-a
            rngb=np.random.default_rng(np.random.SeedSequence([20261205,92,int(t*100),len(label)]))
            boots=np.empty(10000)
            for lo in range(0,len(boots),100):
                n=min(100,len(boots)-lo);ix=rngb.integers(0,N,(n,N))
                boots[lo:lo+n]=delta[ix].mean(1)
            rows.append(dict(t=t,codebook="rot45_minus_axial",metric=label,paths=N,
                alarm_threshold="",healthy_FWER_train="",healthy_FWER_heldout="",
                early3_scan_detection=float(delta.mean()),
                paired_difference_lo=float(np.quantile(boots,.025)),
                paired_difference_hi=float(np.quantile(boots,.975)),
                mean_information_eigenvalue="",direction_x="",direction_y="",H="I",
                Q_output_fro=float(np.linalg.norm(Q0,"fro")),R_fro=float(np.linalg.norm(R,"fro")),
                noise_basis="paired path bootstrap; same keys/noise; codebook-specific healthy thresholds",
                estimator_MSE="single-link state MSE not defined; third-report parameter covariance is in first rows"))
    with (Path(__file__).parent/"synthetic_ladder_c.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
    print(rows)
if __name__=="__main__":main()
