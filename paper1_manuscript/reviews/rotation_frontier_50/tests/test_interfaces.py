import numpy as np
from control_model import geometry, load, replay
from design_objective import coefficient_audit, design_matrices, objective
from experiment import order_statistic, physical
from scanner import scan, window_score


def test_matrix_certificates():
    matrices = design_matrices()
    assert abs(objective(.45, matrices)['Phi_plus']-.7012205486284224) < 1e-12
    certificate = coefficient_audit(matrices)
    assert certificate['derivative_plus_min'] >= .34733
    assert certificate['derivative_minus_max'] <= -.38822
    assert certificate['derivative_projected_max'] <= -.17128


def test_positions_and_strict_threshold():
    A=np.eye(4)
    A[:2,2:]=np.eye(2)
    for width, expected in ((2,0),(3,2)):
        white,*_=geometry(A,np.eye(4)[:2],.02*np.eye(4),.05*np.eye(2),width)
        J=white[:,-2:]
        assert (np.linalg.matrix_rank(J) if len(J) else 0)==expected
    values=np.arange(8192.)[:,None]
    threshold,rank=order_statistic(values)
    assert rank==7784
    assert (values[:,0]>threshold[0]).sum()==408


def test_replay_and_scanner_agree():
    model=load()
    x,y,_,_=physical(model,3,2,0,np.arange(2))
    packets=y[:,:,model.senders]
    keys=np.broadcast_to(np.eye(2),(*packets.shape,2))
    score=scan(packets,keys)
    for tick in (5,6,7,8,50,149):
        width=min(tick+1,8)
        startup=int(tick<8)
        start=tick+1-width
        np.testing.assert_allclose(score[:,tick],
            window_score(packets[:,start:tick+1],keys[:,start:tick+1],
                         *model.legacy_operators[width,startup],startup),rtol=1e-9,atol=1e-9)
    delta=np.zeros_like(packets)
    delta[:,50,3]=[.25,-.5]
    np.testing.assert_allclose((packets+delta-packets)[:,50,3],delta[:,50,3],atol=1e-12)
    np.testing.assert_allclose(replay(model,x,y,delta,score>22),replay(model,x,y,delta,score>22,literal=True),atol=1e-9)
