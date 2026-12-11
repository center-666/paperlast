"""Causal sender/receiver codecs and receiver-local, attack-time-blind guards."""
import numpy as np
import frozen as w5
from common import P

T = P["evaluation_end"]
H = w5.model.H[w5.senders]
LOCAL_H = w5.model.H[w5.receivers]
LOCAL_MAP = H @ np.linalg.inv(LOCAL_H)
LOCAL_R = .5 * np.eye(2)
RAW_COV = w5.R + LOCAL_MAP @ LOCAL_R @ LOCAL_MAP.transpose(0,2,1)
REMOTE_R = w5.R
LOCAL_EDGE_R = np.broadcast_to(LOCAL_R,(6,2,2))
PREVIOUS_MAP = w5.D @ LOCAL_MAP
SMOOTH_COV = .25 * (
    REMOTE_R + w5.D @ REMOTE_R @ w5.D.transpose(0,2,1)
    + LOCAL_MAP @ LOCAL_EDGE_R @ LOCAL_MAP.transpose(0,2,1)
    + PREVIOUS_MAP @ LOCAL_EDGE_R @ PREVIOUS_MAP.transpose(0,2,1))
INV_RAW = np.linalg.inv(RAW_COV)
INV_SMOOTH = np.linalg.inv(SMOOTH_COV)


def quantize(value, rails):
    """One fixed two-coordinate, 16-bit packet per transmitted physical slot."""
    levels = 2**16 - 1
    clipped = np.clip(value, -rails, rails)
    return (2 * np.rint((clipped + rails) * levels / (2 * rails)) / levels - 1) * rails


def encode(y, arm, keys):
    q = np.zeros_like(y)
    if arm.startswith("w5"):
        q = (keys.swapaxes(-1,-2) @ y[...,None])[...,0]
    elif arm == "identity_guard":
        q = y.copy()
    elif arm == "alternating_guard":
        sign = np.where(np.arange(y.shape[1]) % 2, -1., 1.)
        q = y * sign[None,:,None,None]
    else:
        width = 4 if arm.startswith("block4") else 8
        scale = 1. if arm.endswith("_unit") else 1 / width
        for k in range(1,y.shape[1]):
            q[:,k] = scale * y[:,k]
            if (k-1) % width:
                q[:,k] += w5.mv(w5.D,q[:,k-1])
    q[:,0] = 0.
    return q


def decode(received, arrived, arm, keys):
    """Lost and unsent slots may contain NaNs and never enter a usable output."""
    usable = arrived.copy()
    usable[:,0] = False
    out = np.zeros_like(received)
    if arm.startswith("w5"):
        out = w5.mv(keys,received)
    elif arm == "identity_guard":
        out = received.copy()
    elif arm == "alternating_guard":
        sign = np.where(np.arange(received.shape[1]) % 2, -1., 1.)
        z = received * sign[None,:,None,None]
        out[:,2:] = .5 * (z[:,2:] + w5.mv(w5.D,z[:,1:-1]))
        usable[:,1:] &= arrived[:,:-1]
        usable[:,1] = False
    else:
        width = 4 if arm.startswith("block4") else 8
        scale = 1. if arm.endswith("_unit") else 1 / width
        out[:,2:] = (received[:,2:] - w5.mv(w5.D,received[:,1:-1])) / scale
        usable[:,1:] &= arrived[:,:-1]
        usable[:,np.arange(received.shape[1]) % width == 1] = False
        usable[:,1] = False
    out[~usable] = 0.
    if not np.isfinite(out).all():
        raise ValueError("A usable decoded packet contains non-finite data")
    return out, usable


def local_scores(decoded, usable, local_y, arm):
    local = local_y[:,:,w5.receivers]
    score = np.zeros(decoded.shape[:-1])
    if arm == "alternating_guard":
        reference = .5 * (w5.mv(LOCAL_MAP,local[:,1:]) + w5.mv(PREVIOUS_MAP,local[:,:-1]))
        residual = decoded[:,1:] - reference
        score[:,1:] = np.einsum("btei,eij,btej->bte",residual,INV_SMOOTH,residual)
    else:
        reference = w5.mv(LOCAL_MAP,local)
        residual = decoded-reference
        score = np.einsum("btei,eij,btej->bte",residual,INV_RAW,residual)
    return np.where(usable,score,0.)


def receive(y, attack, arrived, arm, keys, fmt, rails):
    q = encode(y,arm,keys)
    raw = q + attack
    radius = rails[None,:,None,None]
    clip_fraction = np.mean(np.abs(raw[:,1:]) > radius[:,1:],axis=(1,2,3))
    if fmt == "q16":
        raw = quantize(raw,radius)
    raw[~arrived] = np.nan
    raw[:,0] = np.nan
    decoded,usable = decode(raw,arrived,arm,keys)
    return decoded,usable,q,clip_fraction
