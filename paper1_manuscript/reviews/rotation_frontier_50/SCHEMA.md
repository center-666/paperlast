# Compact data schema

All NPZ members are numeric, with no pickled objects. Rows are the consecutive trial IDs within a fixed population and scene. The six scene indices are \((0,50),(0,65),(-45,50),(-45,65),(45,50),(45,65)\). The method order is stored in each stage's run configuration, or is B, T, U, F, D for sensitivity.

| Array | Axes and units |
|---|---|
| trial_id | Physical trajectory index within population and scene |
| maxima | Trial, arm. Maximum score over six links and monitored times |
| healthy_mse | Trial, arm. Five-receiver squared error averaged over steps 20–149 |
| early_max | Trial, arm, waveform, edge. Maximum score in first three affected packets |
| first | Trial, arm, waveform, edge. First positive alarm numbered 1–60, with 61 indicating right censoring |
| mse | Trial, arm, waveform, metric. Metrics in order are first three, attack 60, full recovery, first 20 recovery, instantaneous step 52 |
| score_phases | Trial, arm, waveform, phase. Mean over edge/selected times for first affected packet, fully affected windows, first clean packet |
| multialarm | Trial, arm, waveform. Maximum number of simultaneously alarmed monitored edges during the first three packets |
| unprotected | Trial, waveform, metric. Unencoded, ungated reference with no assigned FAR |

The first waveform is the frozen main13 shape. The second uses fixed alternating packet signs in the offline input array. Edge order follows the publicly archived platform. Floating-point scores and errors are stored as float64. Thresholding uses the original precision and a strict comparison. Recovery windows may have different numbers of steps. Each trajectory is averaged over its own window before averaging across scenarios. The step-52 column applies to onset 50 only. Percentile and maximum columns describe trial-average attack-window losses.
