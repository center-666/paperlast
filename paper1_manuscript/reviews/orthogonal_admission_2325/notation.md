# 2.3.25 notation

| Meaning | Notation |
|---|---|
| Node, link, time | Send from $j$ to receiver $i$, index the link by $ij$, put time $k$ last. |
| Sensor and network | $H_i$ gives node $i$'s own measurement. Stacking the $H_i$ gives the network observation. |
| Neighborhood | $\mathcal N_i$ lists incoming neighbors, $\mathcal N_i^{\rm mon}$ the monitored subset, $\mathcal N_{i,k}$ the neighbors retained at time $k$. |
| Update | $K_i$ weights the local innovation and $G_i$ weights the sum from neighbors. $\bar H_i(\mathcal N)$ contains the local block and the summed neighbor block. |
| Link window | $\mathcal O_L$ uses $H_j$ of one sender. $Z_L$ removes the initial state, $W_L$ also whitens the noise and $c_j$ measures the response to the last report. |
| Passive test | $Y_k$ is the nominal stack and $\tilde Y_k$ the received stack. $T_k$ is the total whitened energy. $\tau_0$ gives a nominal single-window probability $p_0$. |
| Matched scan | $S_k$ is the maximum fitted energy. $\tau$ is calibrated using maxima across links and times on nominal trajectories. |
| Paired estimates | $\Delta e_{i,k}$ compares the perturbed and nominal updates with the same fixed set. The expected cross term need not vanish after data-dependent selection. |
| Library and use | $M_u$ is an available matrix. $u_{j,k}$ is the realized index, $M_{j,k}=M_{u_{j,k}}$. |
| Receiver | $b$ means the window passes, $h$ means the key history qualifies, $\varphi=bh$ means use this report. |
| Attack | $\delta_{ij,k}$ in the channel, $M_{j,k}\delta_{ij,k}$ after decoding and $F_{\rm true}\xi$ across the window. |
| Two-sample response | $\gamma$ is the normalized worst-case residual gain. $\mathcal D_\alpha$ is the output dynamics family. |
| Transition choice | $p$ is the half-turn probability. The two quarter-turns have probability $(1-p)/2$ each. |
| Calibration | $\bar\tau$ bounds the threshold at design time. $\tau$ is the calibrated threshold. |
| Design | Actual successor separation $d$, required separation $d_0$, required angle $\psi$, half-width $w$ around the antipode and common rotation $\theta$ (shown as $\theta_{\rm off}$ in the orientation plot). |
| Detector | $F_\ell$ is a candidate, $z_k$ the whitened residual. $V\xi$ collects tested signal coordinates. $T\xi$ is the last decoded attack. |
| Estimation | $\bar E_j$ bounds the expected squared input to one update with rejections counted as zero. It does not specify a conditional mean among accepted reports. |
| Comparison | W4 and U4 correspond to F and U in frozen records. U3 corresponds to T. P42, A10 and Q0 use opposite probabilities 0.42, 0.10 and zero. |
