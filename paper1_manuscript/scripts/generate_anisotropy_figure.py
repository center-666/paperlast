from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures' / 'anisotropy_margin.pdf'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9.5,
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'pdf.fonttype': 42,
})

J = np.array([[0.0, -1.0], [1.0, 0.0]])
axial = [np.eye(2), J, -np.eye(2), -J]
phi = np.pi / 4
rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
rotated = [rotation @ matrix for matrix in axial]

def worst_margin(encoding_set, t):
    dynamics = np.diag([1.0, t])
    values = []
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            residual_map = encoding_set[b] @ dynamics - dynamics @ encoding_set[a]
            values.append(np.linalg.svd(residual_map, compute_uv=False)[-1])
    return min(values)

t_values = np.linspace(1.0, 6.2, 401)
axial_values = np.array([worst_margin(axial, t) for t in t_values])
rotated_values = np.array([worst_margin(rotated, t) for t in t_values])
critical_t = 3.0 + 2.0 * np.sqrt(2.0)

fig, ax = plt.subplots(figsize=(6.8, 2.8))
ax.plot(t_values, axial_values, color='#1f5a8c', linewidth=2.0, label='Axial encoding set')
ax.plot(t_values, rotated_values, color='#d97706', linewidth=2.0, label=r'$45^\circ$ rotated set')
ax.axvline(3.0, color='#64748b', linestyle=':', linewidth=0.9)
ax.axvline(critical_t, color='#64748b', linestyle='--', linewidth=0.9)
ax.scatter([3.0, critical_t], [np.sqrt(2.0), np.sqrt(2.0)], color='#1f5a8c', s=22, zorder=3)
ax.scatter([3.0, critical_t], [worst_margin(rotated, 3.0), worst_margin(rotated, critical_t)],
           color='#d97706', s=22, zorder=3)
ax.set_xlim(1.0, 6.2)
ax.set_ylim(0, 1.8)
ax.set_xlabel(r'Anisotropy $t$ in $D=\operatorname{diag}(1,t)$')
ax.set_ylabel(r'Worst two-step $\sigma_{\min}$')
ax.set_xticks([1, 2, 3, 4, 5, critical_t])
ax.set_xticklabels(['1', '2', '3', '4', '5', r'$3+2\sqrt{2}$'])
ax.grid(True, color='#94a3b8', alpha=0.25, linewidth=0.55)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, loc='upper center', ncol=2)
fig.tight_layout(pad=0.45)
fig.savefig(OUT, bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
plt.close(fig)
print(OUT)
print('t=3', worst_margin(axial, 3), worst_margin(rotated, 3))
print('t=3+2sqrt2', worst_margin(axial, critical_t), worst_margin(rotated, critical_t))
