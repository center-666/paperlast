# Main13 source and reporting audit

## P1 confirmation package notes

Release review corrected the zero-degree first-crossing range (packets 9–12), the ordering of D and R on the alternating waveform, and the scale of normalized g in the finite-grid table. The secondary difference between the two methods’ minimum waveform rates uses four simultaneous marginal intervals (Bonferroni) and interval arithmetic on the two minima. The original reporting code interchanged the method and waveform axes for that interval. The four prespecified primary contrasts use separate calculations.


| Item | Status | Evidence and disposition |
|---|---|---|
| Confirmation protocol label for B | Documented in PROTOCOL.md | The locked `PROTOCOL.json` contains a character-encoding error in the label `alternating ?I`. The executed `src/experiment.py` samples one initial sign per monitored sender and then alternates the axial matrices `I, -I`. The lock and run receipt preserve the original protocol hash. |

| Item | Status | Evidence and disposition |
|---|---|---|
| Zhou direction averaging | Resolved in main13 | Averaging the six archived equal-size cell rates gives 0.4866536458333333 (48.67%). The scheduler is an encoder adaptation with the common GLRT, as specified in its protocol and main13. |
| Fibonacci detector attribution | Resolved in main13 | The signed-permutation schedule paired with the common GLRT reaches 69.81%. Its separate source-style innovation-detector counterpart reaches 56.53%. Main13 distinguishes the interfaces. |
| Periodic initial phase | Resolved in main13 | The receipt specifies one uniform four-state phase per trial shared by all six senders and advancing once per step. The checked rate is 78.71%. A fixed-zero or independent-sender start is a separate result. |
| Historical comparisons and clocks | Keep scopes explicit | The common-G replay measures five affected receivers. The single illustrated IID trajectory represents a recorded sample. The two numerically equal displayed IID and weighted thresholds belong to different calibration records. |
| Geometry versus empirical ordering | Revise scope for a future manuscript | The new balance result and the closed-disk bound have separate conditions. Report the stronger simple comparators on the original waveform and retain the negative two-waveform evidence when making claims about that stress test. |

[Archive and recomputation](tables/historical_audit.json) · [Suggested wording](draft/claim_wording.md)
