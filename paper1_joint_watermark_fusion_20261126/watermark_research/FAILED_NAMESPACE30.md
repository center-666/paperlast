# Split 30 failed execution record

Split 30 was generated after the first preconfirmation lock. A runner metadata bug assigned the final batch's base path ID to every row in a scene/arm. The error was detected by the path-index audit before statistical endpoint analysis. No performance metrics from this namespace were summarized or interpreted.

The four raw output files are preserved under `confirm_20261129_failed_path_index/`. `FAILED_NAMESPACE30_RECEIPT.json` records their original byte sizes and SHA-256 values. The run is excluded permanently from the confirmation evidence. The corrected execution uses split 31 and a separate seed root.
