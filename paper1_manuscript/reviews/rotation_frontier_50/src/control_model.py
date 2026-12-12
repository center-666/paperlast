"""Read the public control benchmark and reconstruct its statistical operators."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
from scipy.linalg import null_space

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parents[1]
PUBLIC = PAPER / 'reviews/dual_residual_common_g_20261212'
PLATFORM = PUBLIC / 'inputs/original_platform.npz'
EXPECTED = '68c5884de284c81e83bd3d987483da39f049f19e84b1527f44d3ea29c6258647'
SCENES = [(a, t) for a in (0, -45, 45) for t in (50, 65)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def load():
    assert sha(PLATFORM) == EXPECTED
    with np.load(PLATFORM, allow_pickle=False) as data:
        fields = ('A', 'Q', 'H', 'R', 'links', 'receiver_ids', 'K_lookup', 'G_lookup',
                  'F_lookup', 'adjacency', 'attack_waveforms', 'rotation_book')
        model = SimpleNamespace(**{name: data[name] for name in fields})
        model.legacy_operators = {(w, s): (data[f'time_blocks_{w}_{s}'], data[f'time_ha_{w}_{s}'])
                                  for w, s in ((6, 1), (7, 1), (8, 1), (8, 0))}
    model.T = 150
    model.senders = model.links[:, 1]
    model.receivers = np.searchsorted(model.receiver_ids, model.links[:, 0])
    return model


def geometry(A, H, Q, R, width, startup=False):
    m, n = H.shape
    powers = np.stack([H @ np.linalg.matrix_power(A, k) for k in range(width)])
    obs = powers.reshape(-1, n)
    innovation = np.zeros((width*m, (width-1)*n))
    for k in range(1, width):
        innovation[k*m:(k+1)*m, :k*n] = powers[k-1::-1].transpose(1, 0, 2).reshape(m, -1)
    covariance = innovation @ np.kron(np.eye(width-1), Q) @ innovation.T + np.kron(np.eye(width), R)
    if startup:
        # The zeroed first slot changes the projected initial-state covariance.
        covariance += obs @ obs.T
        covariance[:m] = 0
        covariance[:, :m] = 0
    parity = null_space(obs.T).T
    white = np.linalg.solve(np.linalg.cholesky(parity @ covariance @ parity.T), parity)
    return white, obs, covariance, powers


@lru_cache(None)
def operators(width):
    model = load()
    if width == 8:
        return model.legacy_operators
    specifications = {(width, 0)} | {(t+1, 1) for t in range(5, width)}
    result = {}
    for count, startup in sorted(specifications):
        blocks, hypothesis = [], []
        for sender in model.senders:
            w, _, _, powers = geometry(model.A, model.H[sender], model.Q, model.R[sender], count, startup)
            blocks.append(w.reshape(len(w), count, 2).transpose(1, 0, 2))
            hypothesis.append(powers)
        result[count, startup] = np.ascontiguousarray(blocks), np.ascontiguousarray(hypothesis)
    return result


def legacy_physical(model, scene, batch, population=2):
    root = [20261207, 904631, 1, 0, scene, population, batch]
    rng = np.random.default_rng(np.random.SeedSequence(root + [0]))
    x = np.empty((32, model.T, 2))
    x[:, 0] = rng.normal(size=(32, 2))
    for t in range(1, model.T):
        x[:, t] = x[:, t-1] @ model.A.T + rng.normal(size=(32, 2))
    y = np.einsum('jmn,btn->btjm', model.H, x)
    y += rng.normal(size=y.shape) * np.sqrt(.5)
    keys = np.random.default_rng(np.random.SeedSequence(root+[1])).random((32, model.T, 50))
    return x, y, keys[:, :, model.senders]


def replay(model, x, y, delta, rejected, literal=False):
    """Original instantaneous retained-set gain recurrence on the five receivers."""
    nodes = model.receiver_ids
    mask = (rejected * (1 << np.arange(6))).sum(-1).astype(int)
    if not literal:
        aggregate = np.einsum('ij,btjm->btim', model.adjacency[nodes], y)
        for edge, receiver in enumerate(model.receivers):
            drop = rejected[:, :, edge, None]
            aggregate[:, :, receiver] += (~drop)*delta[:, :, edge] - drop*y[:, :, model.senders[edge]]
    else:
        aggregate = np.zeros((len(x), model.T, len(nodes), 2))
        edges = {tuple(pair): e for e, pair in enumerate(model.links.tolist())}
        for index, node in enumerate(nodes):
            for sender in np.flatnonzero(model.adjacency[node]):
                e = edges.get((node,sender))
                packet = y[:, :, sender] if e is None else (y[:, :, sender]+delta[:, :, e]) * (~rejected[:, :, e, None])
                aggregate[:, :, index] += packet
    state = np.zeros((len(x), len(nodes), 2))
    error = np.empty((len(x), model.T))
    error[:, 0] = np.square(x[:, 0]).sum(-1)
    for t in range(1, model.T):
        rows = mask[:, t, None]
        state = ((model.F_lookup[rows, nodes] @ state[..., None])[..., 0]
                 + (model.K_lookup[rows, nodes] @ y[:, t, nodes, :, None])[..., 0]
                 + (model.G_lookup[rows, nodes] @ aggregate[:, t, :, :, None])[..., 0])
        error[:, t] = np.square(state-x[:, t, None]).sum(-1).mean(-1)
    return error


def rebuild_waveforms(model):
    eigenvalues, eigenvectors = np.linalg.eig(model.A)
    dominant = eigenvectors[:, np.argmax(np.abs(eigenvalues))].real
    dominant /= np.linalg.norm(dominant)
    vectors = []
    for angle in (0,-45,45):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        initial = 6*np.array([[c,-s],[s,c]]) @ dominant
        output = np.stack([model.H[model.senders] @ np.linalg.matrix_power(model.A, t) @ initial
                           for t in range(60)])
        vectors.append(output)
    vectors = np.stack(vectors)
    energy = np.square(vectors).sum((1,2,3))
    return .5*vectors*np.sqrt(energy[0]/energy)[:,None,None,None]
