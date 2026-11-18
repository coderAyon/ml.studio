# Large-data acceptance — 29 October 2026

## Follow-up — 16 November 2026

Applied read-only active-version access for display/query paths, cached IQR masks and exact profile-derived missing/outlier counts, added cooperative search cancellation between columns, and added an exact NumPy-backed integer search fast path for queries without letters. Nullable integer extension types retain the pandas string path to avoid lossy float conversion above 2^53. Re-ran the same native QWebEngine flow on the same Covertype CSV; its SHA-256 stayed `ea35ca6820fcbe0bdc6707e9ed31e11a9de84f07d88da73b511c737383c271a6`.

| Action | Earlier run: time / max UI gap | 16 Nov: time / max UI gap | 16 Nov peak private memory |
|---|---:|---:|---:|
| Import 581,012 × 55 | 17.72s / 619ms | 13.13s / 162ms | 2,359MiB |
| Search all columns, no matches | 13.28s / 815ms | 6.71s / 146ms | 1,557MiB |
| Last-page navigation | 0.82s / 110ms | 0.51s / 23ms | 1,490MiB |
| Sort all rows | 3.02s / 116ms | 2.05s / 32ms | 1,525MiB |

All measured UI actions in this single native run meet the 200ms event-loop-gap budget, and the full acceptance reports `responsiveness_budget_met: true`. Peak import memory remains about 2.36GiB (effectively unchanged from the earlier run); query peak private memory decreased by about 38%. Search still takes 6.71 seconds. The source-preservation and 20k-row training-limit checks pass. These are single-host observations without renderer-child memory or repeat-run confidence intervals. Cancellation is cooperative between columns; a currently executing pandas conversion or sort cannot be interrupted mid-call.

## Follow-up — 30 October 2026

The current source now shares exact revision metadata/guidance, precomputes import descriptions on a worker, vectorizes stable outlier ranking, runs large positional table queries on a worker with stale-completion rejection, caches bounded pages and rejects over-budget training before target updates/full-frame copies. Original data and the existing capacity limits are preserved.

The final follow-up run on the same host completes every specified native Covertype UI action, with no JavaScript timeout. This is **functional acceptance, not a pass of the200ms responsiveness budget**:

| Action | Time | Maximum main-event-loop gap |
|---|---:|---:|
| Import581,012×55 |22.84s |686ms |
| Last page, exact source positions |0.71s |78ms |
| Full-data descending sort |2.44s |107ms |
| Full-column literal search |11.61s |252ms |
| Clear search |0.89s |21ms |
| Reject full-data training above20k |0.99s |21ms |

Peak sampled main-process working set:1,522.44MiB; renderer processes remain excluded. Source SHA-256 is unchanged. An earlier follow-up run measured16.50s import /3.56s maximum import gap before moving guidance work/reusing fences; it is not mixed into the final timing table. These are single-host observations with cache/system-load variation, not performance guarantees. The remaining import/search budget failures, cancellation and retained-version memory still require work. Current compact follow-up evidence is under `examples/workbench-verified-2026-10-30/`.

The remainder of this document records the **historical29 October baseline**, including failures that the follow-up has since improved. Do not treat those older stalls/timeouts as new measurements of the current source.

**Verdict: computation/data-integrity checks pass within the documented bounds, but large-data UI responsiveness fails. Do not claim market readiness or unrestricted large-data training.** This phase measures the current source IDE; it does not silently increase limits or change training/cleaning behavior.

## Datasets and protocol

- Real [UCI Covertype](https://archive.ics.uci.edu/dataset/31/covertype), Jock Blackard (1998), DOI `10.24432/C50K5N`, CC BY 4.0: **581,012 rows, 54 inputs plus outcome**. The 75,170,064-byte CSV only adds the documented header after decompression. Download/source hashes are retained in the evidence. No source observations were edited.
- A deterministic **250,000-row sample** of that dataset tests chart computations at their current limit; a separate **20,000-row stratified sample** tests the current supervised-training limit. These are explicit subsets, not claims that the full 581,012 rows were trained or charted.
- Explicitly synthetic stress fixtures: **1,000,000 × 12** mixed table with one `sentinel=200` at active row 1,000,000; **5,000 × 501** wide table; **100,000 × 6** transaction-like table for numeric assertions. The synthetic data is not evidence of real-world model quality or business value.
- Host: AMD Ryzen 5 PRO 4650U, 6 cores / 12 logical processors, about 15.33 GiB visible physical RAM, Windows 11, CPython 3.14.7. Timings are observed single-host runs, not comparative benchmarks.
- Cases run in separate processes. Windows working-set/private memory is sampled every 50ms, with 240-second / 3,000-MiB process watchdogs. Main Python/Qt process memory excludes WebEngine renderer children, so it is not total application memory. Short allocation spikes may be missed by sampling. Working set and private committed memory are reported separately.
- Main-event-loop responsiveness uses a 20ms Qt timer. The engineering target of no gap above 200ms is explicitly a test budget. A high median or p95 cannot hide a single multi-second stall.

Data files/wheels stay under ignored `build/`; compact measurements and logs are in `examples/large-data-2026-10-29/`. Original SHA-256 remains unchanged in completed cases.

## Engine checks

| Data / operation | Observed result | Time |
|---|---|---:|
| Full Covertype CSV import | Correct 581,012 × 55 shape | 0.29s |
| Full Covertype quality analysis | 94 actual findings | 4.80s |
| Full Covertype column profile | All 55 columns, correct row/missing counts | 8.93s |
| Full Covertype cleaning preview | Expected filtered counts, read-only preview | 1.61s |
| Apply / Undo / Redo | Correct 283,301 retained class-2 rows; undo restores 581,012 | 0.55s |
| 250k-row histogram/scatter/box/bar/Pearson/Spearman | Real SVG rendering and independently checked count/median/category/point/pair evidence | 0.26–1.58s per chart |
| 1m-row mixed CSV import | Correct 1,000,000 × 12 shape | 0.89s |
| 1m-row analysis / profile | Completes, full counts retained | 9.28s / 6.99s |
| Last-row sentinel evidence | Exactly one flagged sentinel, active row 1,000,000, value 200 | 0.036s |
| 501-column CSV / profile | Every column preserved; first/last 100-row pages contain all columns | 0.15s / 3.55s |
| Train 200 explicitly selected columns | 5,000 synthetic rows; exact retained schema and held-out count | 2.06s |
| Business measures at 100k rows | Correct KPI total, paired profit, scenario and bounded drill-down | 0.80s |

Full Covertype cleaning/versioning reaches approximately **1,198 MiB sampled working set**. The UI run reaches approximately **2,084 MiB** working set and **2,778 MiB private committed memory** in its last attempted action. These memory observations are not hardware-independent capacity guarantees. Full-frame copies in versioning and presentation matter beyond the CSV's 75 MB disk size.

## Training results and limits

On the explicit 20k-row Covertype sample, all methods fit on 15,000 rows, test on 5,000 recorded held-out rows, and predict a separate 100-row input slice. Actual per-run timings and metrics are in `boundaries/covertype-training.json`.

- Decision Tree and Random Forest complete normally.
- Logistic Regression completes inference but emits **`ConvergenceWarning`: iteration limit 100 reached**. Its score is not accepted as evidence of successful convergence or a preferred model. The pipeline already includes training-only scaling; iteration/solver settings and warning presentation need review.
- These random holdouts are resource/correctness checks. Covertype contains spatial structure; no claim of unbiased geographic generalization or superiority over Weka/Orange follows.

Documented guards correctly reject full-size supervised training above 20k rows, visuals above 250k, Business analysis above 100k, exploratory clustering above 10k, more than 200 retained training inputs, and excessive encoded dense width. The wide test then explicitly excludes 300 unused inputs and successfully trains the remaining 200; it does not bypass the limit. A separate file-size check exercises the 250 MB pre-parse guard using a generated temporary file.

**The full 581,012-row dataset cannot currently be trained through Model Lab or Advanced Research.** Both research and guided training retain a 20k-row ceiling; suggesting Research as a generic solution to that limit is misleading and should be corrected.

## Actual native UI failures

The test imports the full real CSV through QWebChannel/file selection, verifies all 55 preview columns and last-page active positions 581,001–581,012, sorts the complete dataset, searches all columns and resets the search.

| Action | Elapsed | Maximum main-event-loop gap | Result |
|---|---:|---:|---|
| Full import and first usable state | 33.85s | **26.19s** | Counts correct; responsiveness fails |
| Open dataset page after import | 0.93s | 32ms | Passes 200ms budget |
| Last-page navigation | 0.78s | 357ms | Correct positions; exceeds budget |
| Sort complete dataset | 1.51s | 433ms | Correct ordering; exceeds budget |
| Search all columns, no matching text | 10.92s | **10.68s** | Correct empty result; responsiveness fails |
| Clear search | 0.97s | 65ms | Full preview restored |
| Click training with full data | 14.02s before automation timeout | Not completed by the JS-response deadline | Engine logs the documented size rejection, but UI interaction fails acceptance |

A second native run reproduces the problem: import takes **35.29s** with a **25.82s** heartbeat gap, and search times out after **12.15s**. Source bytes are verified unchanged after the failed UI acceptance.

The training attempt is **not reported as a crash, successful training or successful UI guard**. The real worker raises the expected size error, while the bridge/evidence refresh prevents the embedded JavaScript callback responding within its deadline. The native test is recorded as failed. Other passing engine tests do not override this result.

Source inspection aligns with the measured stalls: `MainWindow.refresh_data()` computes a full profile on the GUI thread; `StudioBridge.dataset_state()` recomputes profile/outlier evidence for a new revision; table search/sort runs synchronously while constructing bridge snapshots; selected-target guidance can rescan large data during publication. Those paths also repeatedly request full defensive frame copies. This is a performance root-cause lead supported by source and measurements, not yet a completed redesign.

## Prioritized repairs before large-data release claims

1. Compute exact profiles/outlier masks off the UI thread and share them once per immutable revision. Reject stale completions; keep the last consistent presentation until the new result is ready. Do not replace full-data findings with undisclosed samples.
2. Move complete-data search/sort into background queries with revision/query tokens, bounded page output and cancellation. Display loading state without blocking interactions.
3. Check training capacity before expensive target/context changes, repeated dataset copies or starting a doomed fit. Offer a reviewed sampling plan, or a genuinely supported larger-data execution path; do not silently downsample.
4. Surface convergence/resource warnings in actual model results and validate appropriate settings; do not hide them behind a score.
5. Profile retained versions and duplicate frame materialization before claiming million-row interactive support. The 1m-row engine check is not a 1m-row UI acceptance.

## Reproduction

```powershell
.venv\Scripts\python.exe packaging/generate_large_fixtures.py build\large-data-2026-10-29
.venv\Scripts\python.exe packaging/benchmark_large_data.py `
  --data build\large-data-2026-10-29 --output examples\my-fresh-large-data-run `
  --cases covertype-full covertype-charts covertype-training business million wide wide-training guards
.venv\Scripts\python.exe packaging/benchmark_large_data.py `
  --data build\large-data-2026-10-29 --output examples\my-fresh-native-run `
  --cases ui-covertype --timeout 240 --memory-mb 3000
```

Download/decompress Covertype from the credited UCI source and use its documented 55-column header before running the real-data cases; see the stored provenance/checksums. The fixture generator creates only the clearly labeled synthetic cases. Initial harness runs exposed Windows report-file sharing races; those are separated from product failures, corrected with bounded retry/read handling, and the affected core cases were rerun. No watchdog stop is counted as an application pass. The full existing regression suite also passes **459 tests, 14 existing warnings in 69.82s**; it does not cover away these measured native responsiveness failures.
