# Confirmation namespace audit

Only namespaces 30–33 have verifiable raw execution outputs and failure receipts. All remain excluded from inference. Split IDs 34–36 were reserved/unused in the current workspace. In particular, the earlier draft namespace-34 failure claim had no output directory or receipt. Split 36 was rejected at startup because the lock-parent validation expected the code-freeze commit directly as the parent of the lock commit, so no RNG was consumed.

| Namespace | Audit finding | Raw files | Status |
|---:|---|---|---|
| 30 | Path ID used a batch-local/base-offset value rather than a unique global path index | `confirm_20261129_failed_path_index/` | Failed before statistical analysis. Hash manifest is `FAILED_NAMESPACE30_RECEIPT.json`. |
| 31 | Aggregation reused the final contrast's batch-difference vector for other method contrasts | `confirm_20261129_failed_summary_v2/` | Failed at summary audit. Hash manifest is `FAILED_NAMESPACE31_RECEIPT.json`. |
| 32 | Summary code hash did not match the committed v3 execution lock | `confirm_20261129_failed_analysis_v3/` | Failed before valid summary release. Hash manifest is `FAILED_NAMESPACE32_RECEIPT.json`. |
| 33 | Summary code changed after the v4 lock, so the lock hash check refused to release statistics | `confirm_20261129_failed_summary_v4/` | Failed before summary analysis. Hash manifest is `FAILED_NAMESPACE33_RECEIPT.json`. |

Each receipt lists original output filenames, byte sizes and SHA-256 digests. The split-36 lock-parent startup rejection created no confirmation data and has no failed-run receipt. Namespaces 34, 35 and 36 are recorded as reserved/unused in `RESERVED_NAMESPACE_NOTE_20261129.json`. The next planned fresh RNG namespace is split 37.
