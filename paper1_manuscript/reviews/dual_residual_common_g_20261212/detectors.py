"""Causal spatial evidence and full-covariance local/remote parity GLRT."""
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag, null_space, solve_triangular
from scipy.stats import chi2

TIME_SCALE = float(chi2.ppf(.99, 2))


def spatial_maps(local_h, remote_h):
    """Return L_i,L_j with equal state maps, including zero common dimension."""
    if local_h.shape[0] == local_h.shape[1] and np.linalg.matrix_rank(local_h) == local_h.shape[1]:
        remote_map = np.eye(remote_h.shape[0])
        local_map = np.linalg.solve(local_h.T, remote_h.T).T
    else:
        invisible = null_space(local_h)
        remote_map = null_space((remote_h @ invisible).T).T
        local_map = remote_map @ remote_h @ np.linalg.pinv(local_h)
    np.testing.assert_allclose(local_map @ local_h, remote_map @ remote_h, atol=2e-12)
    return local_map, remote_map


def spatial_operator(local_h, remote_h, local_r, remote_r, cross_covariance=None):
    local_map, remote_map = spatial_maps(local_h, remote_h)
    covariance = remote_map @ remote_r @ remote_map.T + local_map @ local_r @ local_map.T
    if cross_covariance is not None:
        cross = local_map @ cross_covariance @ remote_map.T
        covariance -= cross + cross.T
    dimension = len(remote_map)
    if not dimension:
        return local_map, remote_map, covariance, 1.
    white = solve_triangular(np.linalg.cholesky(covariance), np.eye(dimension), lower=True)
    return white @ local_map, white @ remote_map, covariance, float(chi2.ppf(.99, dimension))


def spatial_scores(remote, local, operators):
    scores = np.zeros(remote.shape[:-1])
    normalized = np.zeros_like(scores)
    for edge, (local_map, remote_map, _, scale) in enumerate(operators):
        residual = remote[:, :, edge] @ remote_map.T - local[:, :, edge] @ local_map.T
        scores[:, :, edge] = np.square(residual).sum(-1)
        normalized[:, :, edge] = scores[:, :, edge] / scale
    scores[:, :5] = 0.
    normalized[:, :5] = 0.
    return scores, normalized


def dual_scores(remote, local, keys, temporal, time_operators, spatial):
    time = temporal(remote, keys, time_operators)
    space, normalized = spatial_scores(remote, local, spatial)
    joint = np.maximum(normalized, time / TIME_SCALE)
    joint[:, :5] = 0.
    return joint, space, time


def history_geometry(a, q, local_h, remote_h, local_r, remote_r, width, startup):
    """Project the nuisance initial state and whiten shared process innovations."""
    observations = [(t, kind) for t in range(width) for kind in (0, 1)
                    if not (startup and t == 0 and kind == 0)]
    hs = (remote_h, local_h)
    rs = (remote_r, local_r)
    dimension = sum(len(hs[kind]) for _, kind in observations)
    observability = np.zeros((dimension, len(a)))
    process = np.zeros((dimension, (width-1)*len(a)))
    rows = []
    position = 0
    for tick, kind in observations:
        h = hs[kind]
        sl = slice(position, position+len(h))
        rows.append(sl)
        observability[sl] = h @ np.linalg.matrix_power(a, tick)
        for innovation in range(tick):
            process[sl, innovation*len(a):(innovation+1)*len(a)] = (
                h @ np.linalg.matrix_power(a, tick-1-innovation))
        position += len(h)
    noise = process @ np.kron(np.eye(width-1), q) @ process.T
    noise += block_diag(*(rs[kind] for _, kind in observations))
    parity = null_space(observability.T).T
    covariance = parity @ noise @ parity.T
    white = solve_triangular(np.linalg.cholesky(covariance), parity, lower=True)
    np.testing.assert_allclose(white @ observability, 0., atol=4e-13)
    np.testing.assert_allclose(white @ noise @ white.T, np.eye(len(white)), atol=4e-12)
    filters, ranks = [], []
    for onset in range(int(startup), width):
        response = np.zeros((dimension, len(a)))
        for (tick, kind), sl in zip(observations, rows):
            if kind == 0 and tick >= onset:
                response[sl] = remote_h @ np.linalg.matrix_power(a, tick-onset)
        design = white @ response
        u, singular, _ = np.linalg.svd(design, full_matrices=False)
        keep = singular > max(1e-10*singular[0], 1e-12*np.linalg.norm(response)*np.linalg.norm(white))
        rank = int(keep.sum())
        projected = np.zeros((len(a), dimension))
        projected[:rank] = u[:, keep].T @ white
        filters.append(projected)
        ranks.append(rank)
    return dict(observations=observations, filters=np.array(filters), ranks=np.array(ranks),
                noise=noise, process=process, observability=observability, white=white)


class PassiveHistory:
    """Identity-coded neighbor and trusted local history, suffix-scanned each tick."""
    def __init__(self, model):
        self.geometry = {}
        for width, startup in ((6, True), (7, True), (8, True), (8, False)):
            self.geometry[width, startup] = [
                history_geometry(model.A, model.Q, model.H[i], model.H[j],
                                 model.R[i], model.R[j], width, startup)
                for i, j in model.links]

    def scores(self, remote, local):
        score = np.zeros(remote.shape[:-1])
        ticks = remote.shape[1]
        for (width, startup), geometries in self.geometry.items():
            first, end = (width-1, width) if startup else (8, ticks)
            for edge, geometry in enumerate(geometries):
                pairs = np.concatenate((remote[:, :, edge], local[:, :, edge]), axis=-1)
                window = np.lib.stride_tricks.sliding_window_view(pairs, width, axis=1)
                window = window.transpose(0, 1, 3, 2)[:, first-width+1:end-width+1]
                flat = window.reshape(*window.shape[:2], -1)
                if startup:
                    flat = flat[:, :, 2:]  # first remote report was never transmitted
                filters = geometry["filters"]
                projected = flat @ filters.reshape(-1, filters.shape[-1]).T
                projected = projected.reshape(*flat.shape[:2], len(filters), -1)
                score[:, first:end, edge] = np.square(projected).sum(-1).max(-1)
        return score
