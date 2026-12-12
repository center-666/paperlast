# Frozen main13 platform and practical thresholds

The platform and PDF have the task-specified SHA-256 digests. The reference model has 50 nodes, 596 directed adjacency entries, six monitored edges, five affected receivers, 64 global masks and 57 local retained-neighbor rows. Two distinct links contribute to the same update at receiver 17. Aggregation and gain selection follow the original current-packet gate and past posterior.

The independent construction uses both output differences and a complete observability left null space, with the full covariance of stacked process and measurement noises. Compare Gram matrices across orthogonal bases. The startup windows zero the first packet because it was never sent. Startup whitening includes the original \(I_2\) initial state covariance before zeroing that packet's covariance rows and columns. With a full normal window, the initial-state component is annihilated. This distinction was necessary to reproduce startup.

Over 768 old paths, all times and six monitored links, the reconstructed gate records equal the archive exactly. The first-three events match the corresponding main13 arrays. Maximum MSE discrepancy is \(1.78\times10^{-10}\). The independent SVD score at startup, full-window and segment-boundary checks differs by at most \(1.55\times10^{-15}\) relative to \(1+|S|\). Independent reconstruction of the 60-packet fixture agrees within \(9.10\times10^{-13}\). [Checks](tables/platform_audit.json)

The historical F threshold is 22.126180714571447. The complete-window minimum information coefficients range from 0.312903 to 0.491509. The first norm thresholds are 6.70946 to 8.40908 and the second 9.48861 to 11.89224. Both use strict crossing of the amplitude threshold to reduce the closed-disk miss bound.

| Direction | First packet with bound below one | First below one half | Per-edge three-packet detection lower bound |
|---:|---:|---:|---:|
| \(0^\circ\) | 9–12 | 13–16 | 0 |
| \(-45^\circ\) | 1 | 1 | 0.908875 |
| \(+45^\circ\) | 11–13 | 15–17 | 0 |

The 60-packet total is about 14,751,710.20 for each direction. The first-three energies are 267.69, 5,195.80 and 219.44, respectively. The full-duration normalization greatly increases the early amplitude for \(-45^\circ\). The direction-preserving calculation improves the scalar envelope in 5 of 1,080 distinct edge/direction/packet combinations, with no improvement in the first three packets. The historical F empirical rates by direction are 83.37%, 100.00% and 74.56%. The bound certifies three-packet probability for the strong early direction.

[Per-edge thresholds](tables/edge_thresholds.csv) · [First crossings](tables/early_bound.csv) · [Recalibrated bounds](tables/confirmed_edge_bounds.csv)

The position-only auxiliary model uses \(H=[I_2\ 0]\), upper-right block \(I_2\) in \(A\), \(Q=0.02I_4\) and \(R^{\mathrm{noise}}=0.05I_2\). The two-packet map has rank zero and the three-packet map has rank two. The scanner uses a four-dimensional suffix amplitude prior to actual rank truncation. This auxiliary trial has one edge and separately calibrated thresholds. It uses position-only observations from the historical constant-velocity state form, without carrying over the historical fusion interface. [Rank audit](tables/cv_rank.csv) · [Auxiliary results](tables/cv_position_only.csv)
