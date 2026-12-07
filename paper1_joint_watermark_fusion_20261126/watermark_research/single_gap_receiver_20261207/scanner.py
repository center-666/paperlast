"""Causal W5 scoring on complete records and seven timestamped arrivals."""
from functools import lru_cache
import itertools
import numpy as np
from scipy.linalg import null_space, solve_triangular
import frozen as w5


@lru_cache(None)
def geometry(edge, lag):
    """lag=0 is the complete eight-slot reference; otherwise omit slot 7-lag."""
    times = np.array([t for t in range(8) if lag == 0 or t != 7-lag])
    H = w5.model.H[w5.senders[edge]]
    ha = np.array([H @ np.linalg.matrix_power(w5.model.A, t) for t in times])
    O = ha.reshape(-1, 2)
    # Each two-column block maps one physical process innovation to the arrived rows.
    process = np.zeros((len(times)*2,14))
    for i,t in enumerate(times):
        for k in range(t):
            process[2*i:2*i+2,2*k:2*k+2] = H @ np.linalg.matrix_power(w5.model.A,t-1-k)
    covariance = process @ np.kron(np.eye(7),w5.Q) @ process.T + np.kron(np.eye(len(times)),w5.R[edge])
    Z = null_space(O.T).T
    L = np.linalg.cholesky(Z @ covariance @ Z.T)
    white = solve_triangular(L,Z,lower=True)
    np.testing.assert_allclose(white @ O,0.,atol=3e-14)
    np.testing.assert_allclose(white @ covariance @ white.T,np.eye(len(white)),atol=2e-13)
    if not lag:
        full = w5.W[edge].reshape(14,16)
        np.testing.assert_allclose(white.T@white,full.T@full,atol=2e-13)
    blocks = np.ascontiguousarray(white.reshape(len(white),len(times),2).transpose(1,0,2))
    return times, blocks, ha


def packed_score(report, keys, edge, lag):
    times, blocks, ha = geometry(edge,lag)
    n = len(report)
    width = len(times)
    result = np.zeros((n,width,1))
    w5.kernel()(n,width,1,width,blocks.shape[1],width-1,width,0,
                np.ascontiguousarray(report),np.ascontiguousarray(keys),
                blocks,np.ascontiguousarray(ha),result)
    return result[:,-1,0]


def scan(packets, keys, raw_scores, drop, rate):
    """Score the current packet only. The full branch shares W5's exact scores."""
    complete = np.zeros_like(drop)
    dropped_windows = np.lib.stride_tricks.sliding_window_view(drop,8,axis=1)
    complete[:,7:] = ~dropped_windows.any(-1)
    if rate == 0:
        complete[:,5:7] = True  # Frozen W5 partial startup.
    original = np.where(complete,raw_scores,0.)
    expanded = original.copy()
    eligible = complete.copy()
    if rate:
        # The window ending at k=7 includes slot zero, when W5 sent no report.
        # Its startup convention is handled only by the unchanged complete arm.
        missing = dropped_windows[:,1:]
        single = (missing.sum(-1)==1) & ~missing[...,-1]
        for edge in range(6):
            for lag in range(1,8):
                p,k = np.nonzero(single[:,:,edge] & missing[:,:,edge,7-lag])
                if not len(p):
                    continue
                k += 8
                times,_,_ = geometry(edge,lag)
                cols = k[:,None]-7+times
                expanded[p,k,edge] = packed_score(packets[p[:,None],cols,edge],
                                                     keys[p[:,None],cols,edge],edge,lag)
                eligible[p,k,edge] = True
    return (original,complete),(expanded,eligible)


def information_tables():
    """All legal physical suffixes, in report coordinates at the candidate onset."""
    rows, spectra = [], {}
    words = np.arange(4)[:,None]
    for length in range(1,9):
        if length > 1:
            tails = (words[:,-1,None] + np.arange(1,4)) % 4
            words = np.column_stack([np.repeat(words,3,axis=0),tails.ravel()])
        spectra[f"codes_m{length}"] = words.astype(np.uint8)
        onset = 8-length
        for edge,lag in itertools.product(range(6),range(8)):
            times,blocks,_ = geometry(edge,lag)
            observed = times>=onset
            steps = times[observed]-onset
            design = w5.book[words[:,steps]] @ w5.POW[edge,steps]
            X = (blocks[observed] @ design).sum(axis=1)
            singular = np.linalg.svd(X,compute_uv=False)
            bound = (np.linalg.norm(blocks[observed],axis=(-2,-1))*np.linalg.norm(design,axis=(-2,-1))).sum(1)
            keep = (singular>1e-10*singular[:,:1]) & (singular>1e-12*bound[:,None])
            rank = keep.sum(1)
            lam = singular[:,-1]**2
            tag = f"e{edge}_lag{lag}_m{length}"
            spectra[tag+"_rank"] = rank.astype(np.uint8)
            spectra[tag+"_lambda_min"] = lam
            rows.append(dict(edge=edge,missing_lag=lag,candidate_slot=onset,suffix_length=length,
                             words=len(words),rank0=int(sum(rank==0)),rank1=int(sum(rank==1)),
                             rank2=int(sum(rank==2)),min_lambda=float(lam.min()),median_lambda=float(np.median(lam)),
                             max_lambda=float(lam.max())))
    return rows,spectra


if __name__ == "__main__":
    from coverage import HERE, write_csv
    rows, spectra = information_tables()
    write_csv(HERE/"geometry_summary.csv", rows)
    np.savez_compressed(HERE/"geometry_spectra.npz", **spectra)
