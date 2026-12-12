# P1 long-duration validation: results and manuscript guidance

## Main result

The two waveform experiments do not support a waveform-independent early-detection ranking. On the frozen main13 waveform, alternating two-state coding has the highest three-packet detection rate: 95.29%, followed by T at 87.96%, F at 85.56% and U at 82.79%. On the separately fixed alternating-sign waveform, passive identity coding reaches 74.53% and independent two-state coding reaches 59.44%. Among the five primary design and comparator arms, D has 48.00%, R 47.24%, U 44.60%, F 42.72%, T 37.90%, and B 34.12%. The four prespecified comparisons reverse sign across waveforms.

Thresholds were separately calibrated on 8,192 healthy trajectories per arm. The 8,192 independent healthy validation trajectories produced whole-record FAR between 4.52% and 5.15% across the eleven main arms. The main attack confirmation contains 6,144 paired physical trajectories, each evaluated with both fixed waveforms. The model, gains, noise and key processes came from the frozen main13 platform. A three-packet early-equalized amplitude control, half/double amplitude controls and window lengths 3, 4, 6, 8 and 12 were evaluated separately.

The alternating-sign waveform exposes an estimation cost for simple or poorly matched coding choices. Its attack-window mean MSE is 262.30 for B, 0.66798 for F and 0.13683 for U, versus 0.06581 for T and 0.06790 for D. The observed path-mean maximums are 370.15, 67.16 and 19.67 for B, F and U. These are sample summaries, not theoretical worst-case values. On the original waveform, the same methods have mean attack MSEs 0.05648, 0.05675 and 0.05683. Recovery mean MSE is about 0.05036 for most gated groups.

| Comparison | Main waveform difference | Alternating-sign waveform difference |
|---|---:|---:|
| U − B, per-edge detection by packet 3 | −12.51 pp [−12.92, −12.08] | +10.48 pp [+10.15, +10.82] |
| U − T, per-edge detection by packet 3 | −5.17 pp [−5.63, −4.71] | +6.70 pp [+6.36, +7.04] |

Intervals are paired trajectory bootstrap intervals, stratified over the six direction/onset groups, with 10,000 replicates. Simultaneous Bonferroni 98.75% intervals are in tables/primary_contrasts.csv. A second 2,000-resample bootstrap that also recalibrates thresholds leaves the four signs unchanged. Its intervals are in tables/calibration_uncertainty_contrasts.csv. Rates are path-paired and each path averages its six edge indicators before the scenario-weighted estimate. Counts and denominators are included in the CSV.

## Five requested decisions

1. **Geometry.** Under distinct proper planar rotations, all reachable states with a legal successor, all positive directed transitions, \(\operatorname{sym}D\succeq\alpha I\) with no upper bound, and the lower closed-disk quantile \(1/3<q\le1/2\), the equal-weight balance \(\max\min(g,\beta_q)\) is \(1/\sqrt2\). The reachable absolute-angle codebook and support are uniquely axial with all twelve nonself transitions. At a fixed q, the row probabilities need only have each atom below q. Requiring equality for every q in the interval forces uniform rows. These are codebook/support/probability conclusions for that criterion, not a global optimum over all encoders. A three-state triangle has larger \(\Gamma=\sqrt3\alpha\), but \(\beta_{1/2}=0\). Sparse Q0 has \(g=1/\sqrt2\) and \(\beta_{1/2}=0\). Dense regular six-, eight-, twelve-, sixteen-, twenty- and twenty-four-state grid samples did not reach the four-state balanced point. This is a finite grid check, not a continuous global search.
2. **Practical last-packet bound.** For the frozen \(L=8\) GLRT threshold 22.1261807146, the first norm crossing that makes a scalar distribution-free per-edge missed-alarm bound nontrivial is packet 9–12 for \(0^\circ\), packet 1 for \(-45^\circ\), and packet 11–13 for \(+45^\circ\). A stronger crossing below one-half occurs at packets 13–16, 1, and 15–17, respectively. The derived first-three cumulative lower bound is zero for \(0^\circ\) and \(+45^\circ\), and 0.908875 for \(-45^\circ\). Thus it cannot explain observed early detection for two of the directions. Direction-preserving ellipsoid coverage tightens only 5 of 1,080 edge/direction/packet bounds and does not improve a first-three bound. At the new F threshold the three-packet bound remains 0.908875 on all six links in the strong direction for both waveforms.
3. **Information objective.** The original absolute two-waveform objective strictly decreases on the open interval because the negative-waveform term is limiting throughout. Its supremum is 0.5347527612 as \(p\downarrow0\); it has no maximizer in \(0<p<1/2\). The endpoint \(p=0\) is a two-successor graph and is not the four-state random design. The relative information-retention alternatives have internal roots \(p_R=0.2014990941\) and \(p_D=0.1497399843\). On the frozen 50-node system, D loses to U and F for the original waveform. For the alternating-sign waveform D improves detection relative to U by 3.40 pp and F by 5.28 pp, but D exceeds R by 0.76 pp. These are waveform-specific observations, not a new universal optimum. Full-scan Gaussian single-candidate lower powers are in tables/gaussian_candidate_power.csv. They average a maximum of marginal candidate powers over the 36 words and omit other feasible scan candidates, so they are conservative and do not add window probabilities.
4. **Matched-FAR evidence.** The main detector is fixed to the original causal sustained-onset eight-packet GLRT, recalibrated separately by arm at the 95th percentile of the six-link whole-record score. Healthy FAR and exact binomial intervals are in tables/confirm_health.csv. Detection and paired MSE/tails are in tables/MAIN_TABLE.csv. There is no single leading scheme under both specified waveforms. The alternating-sign waveform's stronger early hit rate does not imply lower fusion error; F and U have substantial MSE tail cost, while B detects 34.12% by packet three and has mean attack-window MSE 262.30.
5. **Main13 claims.** Retain the conditional balanced planar geometry result and the finite-window inclusion bound with its full-rank and conditioning requirements. State that the 50-node bound is informative by packet three only for the strong \(-45^\circ\) direction under full-duration energy normalization. Treat absolute receiver-aware transition weighting as a design choice, not an interior optimum. Do not state a waveform-independent early-detection or estimation advantage for F/U over B/T. See CLAIM_MATRIX.md and ERRATA.md.

## Window and amplitude sensitivity

Under L=3,4,6,8,12, the original-waveform early ranking is stable in the 256-path-per-cell screening subset, with B ahead of T/F/U/D. Under the alternating-sign waveform, U/F/D pass B at the packet-three horizon, but the order varies with p. Half-amplitude rates fall markedly, while doubled amplitude saturates at nearly 100% for the original direction mixture. Equalizing first-three-packet energy changes the alternating-sign direction profile substantially. Each amplitude control reuses the separately frozen L8 health thresholds. Each window length has its own 4,096-path calibration and validation set. These finite-sample sensitivity results do not prove a window-length optimum.

The position-only four-state model has \(\operatorname{rank}J_2=0\) and \(\operatorname{rank}J_L=2\) for \(L=3,4,6,8,12\). The 256-path-per-template-group trial supports the general end-map rank distinction. It has one monitored output and separately calibrated thresholds. No 50-node common-G fusion claim is transferred to this auxiliary model.

## History and source audit

The main13 source checks find Zhou's equal-size six-cell mean is 48.6653646%, consistent with 48.67%. The signed-permutation schedule paired with the common GLRT is 69.81%; its separate source-style innovation-detector counterpart is 56.53%. The periodic phase result uses one uniform initial phase per path shared by six senders and is 78.71%. These are separately calibrated interfaces as documented in tables/historical_audit.json; they are not pooled into the new two-waveform confirmation.

The original manuscript and existing historical results were read-only throughout. The P1 budget attachment was not present, so no unpublished budget file is used. The window-audit branch at a1d329e was inspected for its independent CV and identifiability evidence, but those data were not relabeled as this confirmation.

## Reproduction

From the repository root in PowerShell:

~~~powershell
uv run --python 3.13 --with numpy==2.5.5 --with scipy==1.18.1 --with matplotlib==3.11.2 --with mpmath==1.4.1 --with pytest --with psutil python paper1_manuscript/reviews/rotation_frontier_50/run.py verify
~~~

The compact confirmation arrays are sufficient to regenerate tables and figures. Detailed stage commands, dependencies and resource measurements are in README.md.
