# Main-protocol alignment audit

| Item | Main benchmark | Zhou multiplicative adaptation | Status and qualification |
|---|---|---|---|
| Plant and network | 50-node random geometric graph, frozen $A_U$, $Q$, $R_j$, and $H_j$ | Same archived model and links through the main input generator | Matched |
| Attack scenes | $0^\circ,-45^\circ,+45^\circ$, onsets 50 and 65 | Same six scenes | Matched |
| Amplitude and duration | Half-amplitude waveform, 60 attacked packets | Same source waveform scaled by 0.5 and same 60-packet interval | Matched |
| Physical randomness | Main namespace and trial identifiers | Same physical seed construction and trial identifiers | Matched; paired by physical trial |
| Attack/key independence | Attack timing and parameters fixed independently of keys and physical noise | Same attack parameters; matrix process has a separate seed stream | Matched to the stated threat model |
| Receiver | Causal eight-packet parity GLRT, full scan horizon 5–149 | Same matched GLRT and score horizon | Matched receiver interface |
| Health calibration | 8,192 trajectories, 5% target, ascending order statistic | 8,192 trajectories per encoder, same target and rule | Matched calibration size and target |
| Independent health validation | 8,192 trajectories | 8,192 trajectories | Matched |
| Attack trials | 1,024 per direction-onset cell, 6,144 total | Same | Matched |
| Estimator | Main gated five-receiver estimator | Same gains and gate rule | Matched |
| Zhou encoder | Not applicable | $M=(2I+\beta\beta^\top)/201.007$, $\beta\sim\mathcal N(0,100I_2)$; encode with $M^{-1}$, decode with $M$ | Matrix scale reported; nonorthogonal encoding is an adaptation |
| Threshold | Weighted main threshold 22.107 | Adaptation threshold 21.632, calibrated separately | Same FAR target, separate method thresholds |
| FAR validation | Weighted 5.26% (431/8,192) | Adaptation 5.07% (415/8,192) | Both close to the 5% target |
| Attack energy | Main half-amplitude decoded waveform | Code-domain waveform scaled by the analytic RMS factor; paired decoded energy ratio 0.9996, interval [0.9909, 1.0083] | Matched in expected and observed cumulative energy |
| Source-algorithm coverage | Main measurement-sharing receiver | Zhou matrix family only | Not a full reproduction of Zhou's estimate-sharing architecture or KL detector |

The unified comparison is suitable for an encoder-mechanism adaptation under a common receiver. It does not establish a head-to-head ranking against Zhou's complete published algorithm.
