"""Recover frozen complete-data alarm bits for the three original evaluation ticks."""
import numpy as np


def replay_first_three(geometry, scene, batch, onset, root, policy, alarm_threshold):
    """Same path IDs and draw shapes as physical_paths, confirmation and W5."""
    edges = geometry["unstable_links"][:, 1]
    A = geometry["unstable_A"]
    H, D, W = (np.stack([geometry[f"unstable_e{e}_{name}"] for e in range(6)])
               for name in ("H", "D", "W"))
    rng = np.random.default_rng(np.random.SeedSequence([*root, 0, scene, batch]))
    state = np.empty((32, 150, 2))
    state[:, 0] = rng.normal(size=(32, 2))
    for t in range(1, 150):
        state[:, t] = state[:, t - 1] @ A.T + rng.normal(size=(32, 2))
    # Consume all 50 sensors in original order, select just the six scored senders.
    noise = rng.normal(size=(32, 150, 50, 2))
    ticks = slice(onset - 7, onset + 3)
    reports = np.einsum("eij,btj->btei", H, state[:, ticks])
    reports += noise[:, ticks][:, :, edges] * np.sqrt(.5)
    rng = np.random.default_rng(np.random.SeedSequence([*root, 1, scene, batch]))
    draws = rng.random((32, 150, 50))[:, :, edges]
    codes = np.empty((32, onset + 3, 6), dtype=int)
    codes[:, 0] = (4 * draws[:, 0]).astype(int)
    offsets = np.arange(1, 4)
    for t in range(1, onset + 3):
        prev = codes[:, t - 1]
        bounds = policy[prev[..., None], (prev[..., None] + offsets) % 4].cumsum(-1)
        codes[:, t] = (prev + 1 + (draws[:, t, :, None] >= bounds[..., :2]).sum(-1)) % 4
    # Use floating-point cos(pi/2) as in the archived receiver's axial codebook.
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    quarter = np.array([[c, -s], [s, c]])
    book = np.stack([np.eye(2), quarter, -np.eye(2), -quarter])
    keys = book[codes[:, ticks]]
    signal = .5 * geometry["unstable_fixture_first3"][scene // 2, 0]
    for t in range(3):
        reports[:, 7 + t] += (keys[:, 7 + t] @ signal[..., None])[..., 0]
        signal = (D @ signal[..., None])[..., 0]

    # Eight suffixes share the same unknown initial state coordinates. Apply the
    # archived relative and absolute singular-value tolerances in those coordinates.
    ha = np.stack([H @ np.linalg.matrix_power(A, j) for j in range(8)], axis=1)
    blocks = W.reshape(6, 14, 8, 2).transpose(0, 2, 1, 3)
    alarm = np.empty((32, 3, 6), dtype=bool)
    for t in range(3):
        record = np.einsum("ejri,bjei->ber", blocks, reports[:, t:t + 8])
        template = np.zeros((32, 6, 14, 2))
        bound = np.zeros((32, 6))
        best = np.zeros((32, 6))
        for j in reversed(range(8)):
            action = keys[:, t + j] @ ha[:, j]
            template += blocks[:, j] @ action
            bound += np.linalg.norm(blocks[:, j], axis=(-2, -1)) * np.linalg.norm(action, axis=(-2, -1))
            u, singular, _ = np.linalg.svd(template, full_matrices=False)
            keep = (singular > 1e-10 * singular[..., :1]) & (singular > 1e-12 * bound[..., None])
            components = np.einsum("beri,ber->bei", u, record)
            best = np.maximum(best, np.sum(components ** 2 * keep, axis=-1))
        alarm[:, t] = best > alarm_threshold
    return alarm
