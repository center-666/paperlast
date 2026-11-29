# Failed confirmation execution archive

All failed namespaces remain outside the confirmation analysis. Raw output CSVs are retained with SHA-256 manifests.

| Namespace | Failure | Detection point | Use in inference |
|---:|---|---|---|
| 30 | Path row ID was written as the last batch base offset for each scene/arm rather than the per-path ID. | Path-index metadata audit after simulation, before endpoint analysis. | Excluded entirely. Raw artifacts under `confirm_20261129_failed_path_index/`. |
| 31 | Summary code reused the last comparison's paired batch-difference arrays across all comparisons. | Contrast summary was being run. | Excluded entirely. Raw artifacts under `confirm_20261129_failed_summary_v2/`. |
| 32 | Summary integrity validation rejected the analysis because the aggregation script no longer matched the committed run lock. | Before a valid summary was produced. | Excluded entirely. Raw artifacts under `confirm_20261129_failed_analysis_v3/`. |

Receipts `FAILED_NAMESPACE30_RECEIPT.json`, `FAILED_NAMESPACE31_RECEIPT.json`, and `FAILED_NAMESPACE32_RECEIPT.json` enumerate the original files and hashes. Namespace 33 has a fresh seed root. V4 lock creation and the split-33 runner verify these failed-run manifests before proceeding.
