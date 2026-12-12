"""Finite-word projection and conditional Gaussian power on frozen fixtures."""
from itertools import product
import json
import numpy as np
from scipy.stats import ncx2
from control_model import HERE, PAPER, load
from experiment import write_json
from report import write_csv


def run():
    model=load()
    old=json.loads((PAPER/'results/main13/SUMMARY.json').read_bytes())['threshold']
    locked=json.loads((HERE/'THRESHOLDS.json').read_bytes())['thresholds']['F']
    words=np.array([word for word in product(range(4),repeat=3) if word[0]!=word[1]!=word[2]])
    steps=np.diff(words,axis=1)%4
    probability=np.prod(np.where(steps==2,.45,.275),axis=1)/4
    np.testing.assert_allclose(probability.sum(),1.)
    data=[]
    for edge,(receiver,sender) in enumerate(model.links):
        w,ha=model.legacy_operators[8,0]
        H=model.H[sender]
        D=H@model.A@np.linalg.inv(H)
        for direction,angle in enumerate((0,-45,45)):
            for sigma in (1,-1):
                power=np.zeros((36,2))
                diagnostics=[]
                for tick in range(3):
                    count=tick+1
                    blocks=w[edge,-count:]
                    basis=model.rotation_book[words[:,:count]]
                    coded=(basis@model.attack_waveforms[direction,:count,edge,:,None])[...,0]
                    coded*=sigma**np.arange(count)[None,:,None]
                    white=np.einsum('tri,wti->wr',blocks,coded)
                    powers=[]
                    best=[]
                    for onset in range(count):
                        propagated=basis[:,onset:]@np.stack([np.linalg.matrix_power(D,k) for k in range(count-onset)])
                        X=np.einsum('tri,wtij->wrj',blocks[onset:],propagated)
                        u,s,_=np.linalg.svd(X,full_matrices=False)
                        rank=(s>1e-10*s[:,:1]).sum(1)
                        projected=np.einsum('wri,wr->wi',u,white)
                        energy=(projected**2*(np.arange(2)[None,:]<rank[:,None])).sum(1)
                        assert np.all(energy<=np.square(white).sum(1)+1e-9)
                        powers.append(np.column_stack([ncx2.sf(threshold,rank,energy) for threshold in (old,locked)]))
                        best.append(energy)
                    power=np.maximum(power,np.max(powers,axis=0))
                    diagnostics.append(dict(packet=count,full_white=float(probability@np.square(white).sum(1)),
                        true_onset=float(probability@best[0]),last_packet=float(probability@best[-1]),
                        best_affected_suffix=float(probability@np.max(best,axis=0))))
                for row in diagnostics:
                    data.append(dict(receiver=receiver,sender=sender,angle=angle,waveform=('plus' if sigma==1 else 'minus'),**row,
                        first3_bound_old=float(probability@power[:,0]),first3_bound_confirm=float(probability@power[:,1])))
    write_csv('gaussian_candidate_power',data)
    write_json(HERE/'tables/gaussian_candidate_scope.json',dict(words=36,frozen_threshold=old,confirmation_threshold=locked,
        note='Maximum of 1+2+3 marginal candidate powers, then averaging over the word. Other feasible onset candidates are excluded from this lower bound.'))
