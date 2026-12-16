# Notation for the revised manuscript

| Context | Symbols in print | Convention |
|---|---|---|
| Sensor and report | $y_{j,k},v_{j,k},y^{\rm tx}_{j,k},\tilde y_{ij,k},\delta_{ij,k}$ | Link $j\to i$ has receiver first and time last. |
| Update | $\hat x^-_{i,k},\hat x_{i,k},e_{i,k},K_i,G_i,A^{\rm cl}_{i,\mathcal N}$ | Errors are estimates minus states. |
| Neighbors | $\mathcal N_i,\mathcal N_{i,k},\mathcal N_i^{\rm a}$ | All, admitted and potentially affected neighbors. |
| Watermark | $M_{j,k}, M_u,M_v,\mathcal R(\theta),J,J_{\rm ref},\Pi,\pi_{uv},\mathcal S_u$ | Use $i,j$ only for nodes, $u,v$ for keys, $p$ for opposite turns. |
| Design | $\delta_0,\bar\pi,\underline\pi,d,d_0,\psi,\gamma,\vartheta,\theta_n,\Delta_-,\Delta_+$ | $d_0$ is required separation. $d$ is achieved separation. All proof angles are radians. |
| Window | $\mathcal I_k,L,\mathcal O_L,\mathcal H_L,Z_L,\Sigma_L,\Theta_L,W_L,W_{L,\rm last},c_j$ | $L$ is the sample count. Internally the first offset is zero. |
| Candidate tests | $F_{\rm true}, F_\ell,Q_\ell,\mathsf P_\ell,L_\ell,U_\ell,S_{ij,k},\tau$ | Distinguish the test projector $\mathsf P_\ell$ from the Lyapunov matrix $P_i$. |
| Admission | $b_{ij,k},h_{ij,k},\varphi_{ij,k},V_\ell,V,T,\bar E_j,\kappa_{ij}$ | Detector pass, eligibility and use of the measurement. |
| Estimation | $\|e_{i,k}\|_{P_i,2},\bar\eta_i,\rho$ | Weighted root mean square error, input bound and contraction. |
| Reported comparisons | W4, U4, U3, A10, Q0, P42 | The frozen data store F, U, T, A10, Q0 and P42, respectively. |
| Information | $\underline\lambda_2,\underline\lambda_3,\Phi(p)$ | The first two minimize over individual records. The last averages before taking the smallest eigenvalue. |
