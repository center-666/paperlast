"""Independent spatial, joint-covariance, profile-GLRT and causality checks."""
import numpy as np
from scipy.linalg import block_diag
from detectors import spatial_maps, spatial_operator, history_geometry
from experiment_platform import HERE, setup, score_batch, json_save, sha, PROJECT
import json


def profile_statistic(observability, covariance, response, value):
    precision=np.linalg.inv(covariance)
    residual_precision=(precision-precision@observability @ np.linalg.solve(
        observability.T@precision@observability, observability.T@precision))
    gram=response.T@residual_precision@response
    score=response.T@residual_precision@value
    return float(score @ np.linalg.pinv(gram,rcond=1e-10) @ score)


def main():
    rng=np.random.default_rng(202612125231)
    _,model,_,_,time_ops,spatial,passive=setup()
    examples=(
        (np.eye(2),np.eye(2),2),
        (np.array([[1.,0,0,0],[0,1,0,0]]),np.array([[0.,1,0,0],[0,0,1,0]]),1),
        (np.array([[1.,0,0,0],[0,1,0,0]]),np.array([[0.,0,1,0],[0,0,0,1]]),0),
        (np.array([[1.,0,0,0],[0,1,0,0]]),np.array([[1.,0,0,0],[0,1,0,0]]),2),
    )
    dimensions=[]
    for hi,hj,expected in examples:
        li,lj=spatial_maps(hi,hj)
        assert lj.shape[0]==expected
        np.testing.assert_allclose(li@hi,lj@hj,atol=1e-12)
        dimensions.append(expected)
    # A positive joint noise covariance exercises the spatial cross terms.
    hi=np.eye(2);hj=np.diag([1.2,.7])
    cross=.1*np.array([[1.,.2],[-.1,.8]])
    li,lj,cov,scale=spatial_operator(hi,hj,np.eye(2),np.eye(2),cross)
    mapping=np.concatenate((lj,-li),axis=1)
    covariance=np.block([[np.eye(2),cross.T],[cross,np.eye(2)]])
    np.testing.assert_allclose(mapping@covariance@mapping.T,np.eye(2),atol=1e-12)
    checks=[]
    for edge,(i,j) in enumerate(model.links):
        for width,startup in time_ops:
            g=passive.geometry[width,startup][edge]
            observations=g["observations"]
            # Construct covariance separately from state cross covariances.
            state=[np.eye(2)]
            for t in range(1,width):
                state.append(model.A@state[-1]@model.A.T+model.Q)
            hs=(model.H[j],model.H[i]);rs=(model.R[j],model.R[i])
            raw_cov=np.zeros_like(g["noise"])
            for row,(t,kind) in enumerate(observations):
                for col,(u,other) in enumerate(observations):
                    cross_state=(state[t]@np.linalg.matrix_power(model.A,u-t).T
                                 if t<=u else np.linalg.matrix_power(model.A,t-u)@state[u])
                    block=hs[kind]@cross_state@hs[other].T
                    if row==col:
                        block=block+rs[kind]
                    raw_cov[2*row:2*row+2,2*col:2*col+2]=block
            reconstructed=g["noise"]+g["observability"]@g["observability"].T
            covariance_error=float(abs(raw_cov-reconstructed).max())
            assert covariance_error<3e-12
            value=rng.normal(size=len(raw_cov))
            direct=[]
            for onset in range(int(startup),width):
                response=np.zeros((len(raw_cov),2))
                for row,(tick,kind) in enumerate(observations):
                    if kind==0 and tick>=onset:
                        response[2*row:2*row+2]=model.H[j]@np.linalg.matrix_power(model.A,tick-onset)
                direct.append(profile_statistic(g["observability"],raw_cov,response,value))
            projected=np.square(g["filters"]@value).sum(-1)
            profile_error=float(abs(projected-direct).max())
            assert profile_error<2e-10
            checks.append(dict(edge=edge,width=width,startup=startup,
                               covariance_error=covariance_error,profile_error=profile_error))
    x=score_batch("development_attack",0,0)
    remote=x["physical"].y[:,:,model.links[:,1]]+x["deltas"][2]
    local=x["physical"].y[:,:,model.links[:,0]].copy()
    before=passive.scores(remote,local)
    remote[:,54:]=rng.normal(size=remote[:,54:].shape)
    local[:,54:]=rng.normal(size=local[:,54:].shape)
    after=passive.scores(remote,local)
    np.testing.assert_array_equal(before[:,:54],after[:,:54])
    # The current spatial and weighted temporal branches have the same prefix invariant.
    from detectors import dual_scores
    from experiment_platform import original
    remote=x["physical"].y[:,:,model.links[:,1]]+x["deltas"][0]
    local=x["physical"].y[:,:,model.links[:,0]].copy()
    temporal=original.base.frozen.exp.receiver.matched
    one=dual_scores(remote,local,x["weighted_keys"],temporal,time_ops,spatial)[0]
    remote[:,54:]=123.
    local[:,54:]=-321.
    two=dual_scores(remote,local,x["weighted_keys"],temporal,time_ops,spatial)[0]
    np.testing.assert_array_equal(one[:,:54],two[:,:54])
    fingerprints=json.loads((PROJECT/"results/main13/FILE_SHA256.json").read_bytes())
    for name,expected in fingerprints.items():
        assert sha(PROJECT/name)==expected,name
    json_save(HERE/"ALGEBRA_AND_CAUSALITY.json",
              dict(passed=True,rectangular_common_dimensions=dimensions,checks=checks,
                   shared_process_covariance="independent construction matches, including all cross-node blocks",
                   statistic="full joint covariance profile likelihood equals parity subspace projection",
                   future_record_prefix="bitwise unchanged",frozen_fingerprints=len(fingerprints)))
    print("Algebra, shared covariance, profile GLRT and future-prefix checks passed.")


if __name__=="__main__":
    main()
