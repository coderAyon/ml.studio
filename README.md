# ML Studio — current engineering status

**18 November 2026 — Native app logo:** added the ML Studio purple `ml` icon in multi-resolution Windows ICO format. The Qt application and main window set it directly, and startup assigns a stable Windows AppUserModelID before creating `QApplication` so the taskbar groups the window as ML Studio rather than generic Python. Both PyInstaller specs embed the same icon for future builds. The source-loaded workspace launcher reads the icon directly; restart ML Studio to see it in the title bar and taskbar.

**18 November 2026 — Complete Code Lab project workflow:** added guided notebook projects for classification, regression and clustering. The generated notebooks include dataset checks and plots; supervised projects compare a baseline and models with fold-fitted preprocessing and cross-validation on training data, then evaluate once on a reserved holdout and export predictions plus a `skops` model artifact. Clustering prepares numeric features, fits KMeans, reports silhouette only when defined, and exports a PCA view and labeled rows. A `.mlproject.zip` carries the notebook, dataset snapshot, README, pinned requirements and allowlisted generated outputs. Bundle hashes, paths and size are checked; opening a project never runs notebook cells or loads its model. **Full suite: 583 passed, 14 warnings in 225.94s.** Scope: three guided tabular starters; the notebook remains editable Python, and availability of extra packages depends on the local environment. Project data is capped at 1 GB and notebooks at 8 MB.

**18 November 2026 — Launch flow and visual polish:** removed the fixed post-render splash delay; the animated chart stays visible while the embedded workspace loads and fades only after the page is ready. The main window is sized for its final maximized work area before reveal, avoiding a small-window resize jump. A root-launcher acceptance run completed in **4.68s** (page ready at 4.27s), opened maximized at **1280×672**, and confirmed splash-before-reveal plus single-instance activation. White mode now uses deeper lavender surfaces, clearer borders/text, and a stronger purple action/navigation hierarchy. Verification: startup tests **10 passed**; full suite **572 passed, 14 warnings in 183.19s**. This was a source-loaded root launcher check, not a rebuilt frozen or clean-machine distribution check.

**18 November 2026 — Code Lab package installation:** added a compact **Add a Python package** panel and an **Install** action on recognized missing-package errors. It runs pip asynchronously with the same interpreter as the Code Lab kernel, validates a single distribution name, captures installer output, supports cancellation, and offers a kernel restart after success. Nothing installs automatically. The source app may use its configured package index or pip cache; internet may be needed. Frozen builds explain that the dependency must be bundled and rebuilt. `pip install ...` typed into a Python cell still gets an import/install suggestion instead of a syntax-only traceback. **Focused Code Lab/UI suite: 52 passed; full suite: 570 passed, 14 warnings in 191.52s.**

**18 November 2026 — Code Lab install-command guidance:** entering `pip install ...`, `!pip install ...` or `%pip install ...` into a Python cell explains that it is a terminal command. If the package is already present, the suggestion offers a real Python import (for example, `pip install matplotlib` → `import matplotlib.pyplot as plt`, with `plt` already loaded). If it is missing, it identifies the package and offers the explicit install action or a PowerShell command targeting the active source environment; frozen builds need to be rebuilt. The suggestion appears before collapsed traceback details; applying an import suggestion only edits the cell. Common import/distribution aliases and pip upgrade flags are recognized.

**17 November 2026 — Code Lab cleanup, libraries and command audit:** removed the redundant “Local Python notebook” banner. The Python kernel continues to run normal imports, now with Seaborn 0.13.2 and Statsmodels 0.15.0 pinned beside the existing scientific stack; the portable build spec collects both packages. Missing known libraries now show their package name and an environment-specific install/rebuild next step, while common `sns`/`sm` aliases, misspelled imported symbols and more scikit-learn names get reviewable suggestions. Added an end-to-end smoke test for every `ml.*` command shown in the guide, plus real Seaborn rendering and Statsmodels execution. **Full suite: 550 passed, 14 warnings in 181.60s.** A fresh no-index environment installed all **46** locked wheels, passed `pip check`, and passed the 44 focused Code Lab/UI tests in 56.83s. The source-loaded project-root EXE uses this local environment; the separate frozen candidate was not rebuilt or accepted with these added libraries. Known-package install suggestions do not make every Python package preinstalled or install unreviewed packages automatically.

**17 November 2026 — Startup reveal and loading feedback:** fixed the saved-minimized-state path: the workspace now clears `Minimized` and opens maximized after splash, including when a second launch activates an existing instance. Splash startup IPC is asynchronous, shows live phase text and animated dots, and the main window is revealed after 45 seconds even if the embedded page never reports ready. Startup polling now allows only one browser query at a time. Full suite: **545 passed, 14 warnings in 148.94s**; startup tests: **8 passed**. Actual project-root `MLStudio.exe` acceptance passed with the system Python removed from `PATH`: 5.73s to ready, 196 splash frames, maximized 1280×649 window, splash closed before reveal, and repeat launch activated the same process. `compileall` and `git diff --check` pass. Qt WebEngine still prints GPU diagnostics during passing GUI tests. The root launcher loads these source changes directly; no EXE rebuild was needed. This is a build-machine check, not clean-machine installer acceptance.

**17 November 2026 — Video-guided ML learning tasks:** Code Lab now has `ml.map_values` for explicit category encoding such as `{"No": 0, "Yes": 1}`. Missing labels are preserved; an unexpected category raises an actionable error by default instead of becoming a silent null. Dataset visuals adds a read-only missingness map with a present/missing color key, up to 300 deterministic evenly spaced rows, exact all-row totals and a per-column count table for 1–40 selected fields. Existing Code Lab commands already support median/mode fill and one-hot encoding. **Focused suite: 53 passed; full suite: 543 passed, 14 warnings in 211.24s.** `compileall`, Web JavaScript syntax checks and `git diff --check` pass. Qt WebEngine still emits GPU/shared-image diagnostics during GUI tests, which exited successfully. No new dependency or frozen EXE rebuild.

**17 November 2026 — Compact Settings access:** moved Settings from the bottom of the sidebar to a small gear icon beside the light/dark theme control in the top-right toolbar. The icon has an accessible name and tooltip, opens the same Settings page, and shows an active state there. The sidebar Settings entry was removed. Full suite: **536 passed, 14 warnings in 126.64s**; JavaScript syntax and `git diff --check` pass. Qt WebEngine emitted GPU context-loss diagnostics during UI tests, but pytest completed successfully. The source-loaded launcher reads these files directly; no frozen package was rebuilt.

**17 November 2026 — Empty workspace sidebar:** removed the “Start here / No dataset loaded” sidebar card when there is no active dataset. The workspace mode selector stays visible; dataset import remains available from the Workspace screen and Dataset explorer. Focused embedded-UI tests: **6 passed**; `business.js` syntax and `git diff --check` pass. The source-loaded launcher reads these files directly; no frozen package was rebuilt.

**17 November 2026 — Workspace mode clarity:** moved the mode selector out of the dataset card and placed it under the brand as a separate “Choose a workspace” section. The full **Machine learning** and **Business analysis** names now include a short description of the work each mode supports, and the helper text explains that the sidebar tools change with the selected goal. The focused embedded-UI suite passes 5 tests; the full suite passes **534 tests with 14 warnings in 113.57s**. `business.js` syntax and `git diff --check` pass. Qt WebEngine emitted GPU shared-image diagnostics during the run, but pytest exited successfully. The source-loaded launcher reads these files directly; no frozen package was rebuilt.

**17 November 2026 — Code Lab data-preparation commands:** added copy-safe `ml.*` notebook helpers for dropping/keeping/renaming columns, mean/median/mode/constant/automatic missing-value filling, row removal, value replacement, duplicate removal, scaling, type conversion, one-hot encoding, IQR outlier capping/removal, and log transforms. A local command guide inserts examples into the selected cell. Recognizable command, column, and option typos can show a specific correction; **Use suggestion** previews it in the editor and never runs it. The helpers only transform the notebook DataFrame, preserving the active ML Studio dataset and source CSV. Verification: **533 tests passed, 14 warnings in 109.58s**; JavaScript syntax checks and `git diff --check` pass. GUI tests emitted Qt WebEngine GPU context diagnostics, but the suite exited successfully. Notebook Python remains explicit user code and is not sandboxed.

**17 November 2026 — Workspace, Visuals and Code Lab:** the Workspace landing view no longer opens the full dataset table automatically; the full table, search and column controls are available under **Visuals → Data table**. Code Lab is pinned in the left navigation. Common Python name/attribute typos, missing imports for selected common scikit-learn symbols, and a missing statement colon now show a suggested edit with a preview; **Use suggestion** only places it in the editor, and the user must review and run it. Verification at that step: **518 tests passed, 14 existing warnings**, including embedded-UI checks for table navigation and review-before-run behavior. The app and kernel remain local. Explicit notebook code is not sandboxed and has the current Windows account’s file/network permissions. The Code Lab uses the existing Python environment; no new runtime dependency was added. The source-loaded project launcher needs no rebuild; a previously frozen portable package must be rebuilt before it contains this feature.

**16 November correctness and workflow follow-up:** the current full suite passes **502 tests with 14 warnings in 72.97s**. Rare-class grouped/time validation now reports incomplete class coverage instead of misleading metrics, skips folds that cannot train, and keeps final-holdout state unchanged after cancellation/failure. Workflow project files now carry typed snapshots for file-backed CSV nodes so a moved source can be reopened; project data is validated before workspace state is committed. Large-integer histograms retain exact bin labels, cancelled table searches keep their filters and offer an explicit retry, and Business reports show applied filters plus the newest trend page. JavaScript syntax checks, Python compileall, and native WebEngine acceptance pass. On the same 581k × 55 Covertype file, import/search event-loop gaps improved from 619/815ms to 162/146ms; search went from 13.28s to 6.71s and its peak private memory from 2,524 to 1,557MiB. Import peak memory remains 2.36GiB. See [large-data measurements and limits](docs/LARGE_DATA_ACCEPTANCE_2026_10_29.md). This is a correctness/performance increment, not release sign-off: clean-machine installer/offline acceptance remains incomplete. Workflow project files can be larger because they include CSV snapshots.

**29 October large-data acceptance:** tested real UCI Covertype (581,012 × 55), a 250k chart sample, 20k training sample, synthetic 1m-row mixed data, 501-column data and 100k Business analysis. Core numeric/integrity/guard checks pass in their stated scopes, but native UI import/search repeatedly fails responsiveness: 25.82–26.19s import heartbeat stalls and roughly11–12s all-column search, including a JS-response timeout. Full-data training remains unsupported above20k; Logistic Regression on the20k sample emits a convergence warning. Main UI process alone reaches about2,084MiB sampled working set. The full existing suite still passes459 tests; this does not make the large-data UI acceptable. See [report, limits and prioritized repairs](docs/LARGE_DATA_ACCEPTANCE_2026_10_29.md) and [raw measurements](examples/large-data-2026-10-29/verification.json). No production functionality was changed during this measurement phase.

**29 October distribution follow-up:** fixed source/frozen splash dispatch with private Qt local-socket IPC and built a current self-contained candidate without replacing the root launcher. A new environment installs all 39 locked wheels with `--no-index` and passes **459 tests / 14 existing warnings**; the original environment also passes 459. A relocated bundled runtime uses only its own modules with Python removed from PATH, passes 6 model/prediction checks and 11 reactive-workflow checks, and handles repeated launch/splash closure. Observed cold/warm startup: 42.39s / 5.70s. The older audit smoke has a stale selector and is not counted as passing. See [distribution evidence and open gates](docs/DISTRIBUTION_ACCEPTANCE.md). This remains an unsigned portable candidate; clean-machine/installer, cancellation/recovery and resource acceptance are still required before launch.

**29 October release-readiness increment:** repaired shared held-out evidence validation and stale explanation invalidation; categorical cleaning previews and exact quality counts; strict skops model manifest/pipeline agreement; preparation-aware research width, effective seed/config provenance and fail-closed legacy execution. Windows lock now includes skops/prettytable/wcwidth. **453 tests passed, 14 existing warnings, 61.26s**; actual root EXE **19 native checks passed**. Business mode separately passes eight checks including **48 layouts**; the ML interface also passes **48 layouts**. Independent scoped re-review passes **86 targeted tests**. Boolean research preparation and SQLite connection cleanup are repaired too. Source CSVs remain preserved. See [verified changes and remaining launch gates](docs/RELEASE_READINESS.md) and [machine-readable evidence](examples/release-readiness-2026-10-29/verification.json). Clean-machine installer, cancellation/recovery and measured scale acceptance remain open; this is not a commercial-release sign-off.

**Business analysis mode (29 October):** choose Business analysis under the sidebar mode switch for a separate offline BI workspace: explicit KPI measures, paired revenue/cost profit, segment/Pareto analysis, shared filters and segment-click drill-down, UTC time buckets, pivot tables, target/what-if sensitivity and local HTML/CSV reports. Report definitions and project configuration can be saved/reopened; changing mode preserves the ML workspace. The active dataset name is now bold below the brand with its remove button alongside it, replacing the top-right removal control. See [usage, verified scope and remaining enterprise differences](docs/BUSINESS_MODE.md). This does not claim complete Power BI/Tableau parity or a forecasting engine.

**29 October chart presentation:** dataset visuals now use a consistent lavender plot surface, clearer axes/grid/typography, actual histogram median references, labeled small bar charts, stronger boxplot medians and annotated correlation coefficients. The interactive scatter highlights the same flagged positions as its exported chart; correlation cells expose exact coefficients and finite pair counts on hover. Undefined correlations remain blank/marked, not zero. Shared styling also covers question-driven and grouped lab plots. Native five-tab/customization/export checks and screenshots: `examples/charts-verified-2026-10-29/`. Statistics and sampling protocols are unchanged; interactive SVG appearance and exported Matplotlib images are distinct renderers of the same evidence.

Light mode now combines white data surfaces with a lavender workspace/sidebar, purple-tinted section/table headers, clearer selection and purple primary actions. The palette is scoped to Light; Dark and High contrast retain their colors. Representative palette contrast checks and native responsive screenshots are in `examples/lavender-light-verified-2026-10-29/`. No processing or model behavior changed.

**29 October interface update:** readable system-font sizing, consistent 12px action/label text, 800×600 minimum window support, stacked narrow-window work areas, wrapping controls and locally scrolling tables/canvas. Navigation motion is shorter and starts near full opacity; rebuilt workflow nodes no longer replay drop animation. Light/dark acceptance covers 48 page/theme/size combinations at actual 800/1024/1440px widths, with no whole-page horizontal overflow and reduced-motion animations stopped. See [interface evidence](examples/interface-verified-2026-10-29/result.json). Full Python suite: **365 passed, 14 warnings**. This is scoped layout acceptance, not complete accessibility or all-device certification.

**Correctness increment 2 is also verified:** project snapshots use typed-v4 and Research Packs use schema 2, preserving boundary integers, null masks, supported timestamp units/timezones, nominal domains and import provenance; legacy readers remain. **365 tests / 16 root-EXE checks passed.** See [format boundaries](docs/DATA_SNAPSHOT_FORMAT.md). This is a historical checkpoint; the 29 October release-readiness update above supersedes its open-issue list.

**Correctness increment 1 verified (28 October):** retained dataset versions now have immutable revision IDs; replacement undo branches cannot revive old workflow/association outputs or authorize their export/model activation. Clustering cache signatures include the resolved input columns. Full suite **285 passed, 12 warnings**; actual root EXE **13 native checks passed**. Source bytes and visible version numbering are preserved. Evidence: [phase 1](examples/engineering-correctness-2026-10-28/phase1-verification.json). Snapshot fidelity, shared holdout validation and other P0 repairs remain pending at this checkpoint.

ML Studio is an offline-first Windows tabular machine-learning workbench using Python, Qt WebEngine, local JavaScript, scikit-learn and SQLite. It competes in selected workflows; complete Orange/Weka parity or universal superiority is not claimed.

**28 October 2026 audit, baseline `3f24d03`:** 271 tests passed (12 warnings), the actual root EXE passed 10 isolated native acceptance checks, and the existing environment passes `pip check`. Additional probes found real correctness gaps in revision-cache identity, integer/project and timestamp/research persistence, finding counts, categorical previews and held-out explanation validation. These were baseline failures in the audit-only phase; subsequent repair status is documented above. See the [source-based engineering audit](docs/ENGINEERING_AUDIT_2026_10_28.md) and [three proposed correctness improvements](docs/superpowers/plans/2026-10-28-engineering-correctness.md). Passing tests are scoped evidence, not completion of every workflow.

Open the existing project-root **MLStudio.exe** to run the current source with its local `.venv`; the EXE alone is not an installer or a portable application. The Windows dependency lock now includes skops and its required prettytable/wcwidth pins. Current-environment checks pass; clean-machine installer and fresh lock-only installation acceptance remain open. The original audit itself changed no application code; subsequent verified increments are documented above. Current status is also summarized in [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md).

The earlier UI/release notes below are historical. Their test totals, old navigation/shortcut names and superseded limitations describe those updates, not the current capability inventory. Use the audit for current implemented/partial/missing status.

# Stronger standard Light theme

Light mode now uses a slate-gray workspace, dark navy text, clearer secondary labels, visible card/input borders, tinted section headers and stronger purple selection/primary actions. Disabled controls remain visibly disabled without fading all their text. Corners and shadows are restrained for a more conventional desktop UI. The override is scoped to Light only; Dark and High contrast light keep their existing palettes. No features or calculations changed. Native screenshots and representative text contrast measurements are in examples/light-standard-verified/. Restart the same project-root EXE to load the styling.

# Dedicated dataset visuals

Dataset visuals appears directly below My dataset and is also linked from the dataset table. It provides direct Scatterplot, Histogram, Boxplot, Bar chart and Correlation tabs without writing a question. Numeric measurements, categories and summaries are editable. Customization includes title/axis labels, palette, opacity, scatter size, histogram bins, grid, bar orientation/order/top groups and expanded chart viewing. Charts and summary tables can be exported as PNG/SVG/CSV.

**Missingness map** shows present versus missing cells for 1–40 selected columns. It draws up to 300 deterministic, evenly spaced active rows for readability, while the exact missing totals and per-column percentages use the full active dataset. The chart and counts are read-only; use Prepare data to review and apply imputation.

Outlier evidence supports finite-value 1.5 × IQR and absolute Z-score >3 (population standard deviation), with highlighted scatter points/histogram bounds, rule limits and an exact flagged-row preview. Boxplot points retain their conventional IQR interpretation. Counts use all active rows; at most 50 flagged rows are displayed, and all flagged records can be exported separately. Scatter shows at most 5,000 deterministic sampled finite pairs. Flagging does not remove records or train an anomaly model.

Correlation supports Pearson, Spearman and Kendall, sorted pair coefficients, pairwise finite-row counts and matrix-table export. Kendall is limited to 10,000 active rows; correlation matrices use at most 20 selected numeric columns. Missing/infinite values are excluded per numeric calculation, constant/insufficient coefficients remain blank, and association does not establish causation. General dataset visuals limit: 250,000 active rows. Changing dataset/version invalidates the previous plot; ordinary projects do not persist its session settings or figure. Question-driven visuals and all earlier tools remain available. Native evidence: examples/dataset-visuals-verified/.

# Easier full-data viewing, train/test and round workflows

Dataset table controls now expose Show all columns, searchable column choices, select/hide matching columns, a first-five shortcut, wrapping and an expanded full-preview mode with sideways scrolling. All data columns are included by default; the table still paginates 100 rows at a time and searches all rows. Viewing selections never alter the dataset or training features. Row identity columns remain pinned while scrolling sideways. A document-fragment rendering issue that could leave the prior screen visible when opening Dataset is fixed.

The prediction screen puts the answer column first and suggests a category/number goal from its recorded type/examples/cardinality. This is a reviewable heuristic, not a claim to know a column's meaning; manual goal selection remains available. One button runs both training and held-out testing. A visible record-count plan and an optional 10–40% test share agree with the real training/comparison metadata. Existing advanced validation tools remain available for group/time data. Workflow training still uses its own default holdout protocol.

Workflow nodes are circular with larger ports. Click or keyboard-activate library steps to add them, with automatic connection after a selected data-producing step. Connect two steps also works by clicking entire nodes; cycle and occupied-input checks explain invalid connections. Existing drag/drop, move, port connection, starter flow, layout, zoom, minimap, properties, delete, graph Undo and execution remain accessible. Optional arrangement controls and settings fold away to keep the canvas clear. Native evidence: examples/easy-verified/.

# Student workspace presentation

The desktop now presents the same tools as a student learning workspace: familiar navigation labels, a four-step learning path on the main working pages, brief page introductions and expandable technical explanations. A Quick help drawer contains page-specific guidance and a searchable glossary of ML terms. It supports keyboard focus, Tab navigation and Escape to close. Detailed detection limits, cautions, chart examples, result settings and specialist tools remain available; no computation or feature was removed by this presentation update. Expanded explanations persist through status refreshes during the session. Light, Dark, high contrast and reduced motion remain supported.

Native verification covers control identities across all 18 pages, the actual training/question/outlier flows, the searchable help drawer, preserved disclosures and Light/Dark screenshots. Representative normal text is checked for 4.5:1 contrast; this is scoped evidence rather than a complete accessibility certification. Evidence is in examples/student-verified/. Restart the same project-root EXE to load the UI.

# Minimal workspace and dedicated preprocessing

The sidebar now has seven everyday destinations: Overview, Dataset, Preprocessing, Visualize, Train / compare, Results and Advanced tools. Existing research, workflow and reporting sections remain accessible through the hubs. Dataset inspection is separated from cleaning; detailed row/column information stays available in a disclosure below the table.

Preprocessing lists actual findings on the left. Selecting an outlier, missing-value, duplicate or label finding opens exact matching rows on the right (up to 30 rows / 20 columns), with retained indices and active row positions. Outlier evidence shows finite-data quartiles and IQR limits. Before/after changes stay inline, with counts for affected rows, changed cells, missing entries and removed rows. Reviewed operations create undoable dataset versions and replay through project files. Capping/removing IQR outliers and dropping missing rows are available as explicit operations; detected extremes are not automatically treated as mistakes.

The training plan supports mean/median numeric filling, standard/robust/no scaling, keeping outliers or training-only IQR capping, and explicit input feature exclusions. Category mode/one-hot encoding remains automatic. Learned preparation is fitted only on training rows and reused for prediction. The plan is saved with ordinary projects and used by simple training, its three-method comparison and workflow training; Advanced research uses its own declared fold settings. Whole-dataset imputation/IQR transformations must be undone before predictive evaluation. Training-only zero-IQR features remain unchanged.

Train / compare starts with task and outcome selection, then one primary Train button and a default starting method. Other algorithms and a three-method exploratory comparison are optional. Main metrics appear first; detailed metrics remain expandable. Outcomes are not guessed. Visual requests now also support numeric/ISO-date trends with separate series, category percentage shares with an explicit denominator, and up to six separately reviewed questions.

The contest explanation and short demo plan are in [docs/PRODUCT_VALUE.md](docs/PRODUCT_VALUE.md). No claim of exclusive features or proven superiority over other tools is made. Restart the same project-root EXE to load the latest local source.

# Requirement-driven visual summaries

Visual Analytics now starts with a local visual request builder: write one requirement using the actual CSV column names, click Understand requirement, review/edit the plan, then Calculate visual summary. English plus a supported set of Bengali/Banglish keywords are matched with deterministic rules; this is not an unrestricted language model. Ambiguous or unsupported requests show interpretation questions. A manual plan editor remains available.

Supported results: grouped bar charts with mean/median/sum/count/min/max/sample standard deviation, vertical subplots per group, histogram, scatter, box plot, correlation heatmap and missingness. Controls include a single explicit row filter, sorting/top-N groups, bar direction, bins and custom title/axis labels. Written filter conditions must be specified in the controls; the parser does not execute arbitrary code or interpret arbitrary conditions.

Results include actual summary tables, calculated observations, group sizes and finite-measurement counts, dataset/version and row/missingness/sampling details. Up to six result cards remain in the current session, each exportable as PNG, SVG, CSV, offline HTML report or JSON plan/result. JSON does not include the dataset. The board clears on dataset/version changes; ordinary project files do not persist it. Export reports before closing. Requests support at most 250,000 active rows, 30 displayed groups, 12 grouped measurements, 20 correlation columns and 40 missingness/box columns. Scatter plots show at most 5,000 deterministic sampled finite pairs; correlation still uses all finite pairs. Old Lab studio/chart tools remain under More visual tools. Close and reopen the unchanged project-root EXE to load the update.

# Dataset information update

Dataset Explorer now includes a beginner overview of records, fields, complete rows and rows with missing cells. Expand dataset facts for cell totals, duplicate definitions, empty rows, constant/empty columns and memory. The column explorer includes recorded/distinct counts, examples, contextual review advice, finite-value mean/median/spread/quartiles, zeros/negative/infinite counts and frequent-value percentages. The row inspector accepts a 1-based position in the active dataset and shows all values, types, missing flags and the retained index, independently of table filtering/sorting. Profiles cover all active rows; row details clear when the active dataset version changes. Detailed information stays collapsed initially. Close and reopen the existing EXE to load the interface update.

# Group summaries and lab charts

Visual Analytics now opens with Lab studio. Import a CSV, choose a grouping column and numeric measurements, then use Average by group, Count each group, or Feature means per group. The latter draws one vertically arranged subplot per observed group, covering the three tasks in the supplied lab sheet. Custom chart titles and axis labels, mean/median/sum/min/max/sample standard deviation, summary CSV and PNG/SVG chart export are available. Calculations include all dataset rows (maximum 30 groups and 12 selected measurements); missing group labels are retained and invalid measurements are excluded per feature. Results clear when the active dataset version changes. Uses the same project-root launcher after restart.

# Appearance update — Light, Dark & motion

Light and Dark now cover the complete embedded interface, including tables, workflow canvas, popups, chart labels, research pages and native advanced-import controls. The sun/moon button beside Help switches themes; Settings also offers Light, Dark and High contrast light. Theme preference persists locally. Dark mode is enabled for the next normal application launch.

Light mode uses darker navy text, stronger labels/active states, white cards against a tinted workspace, clear borders and restrained shadows. Page entry, card appearance, hover/press feedback, result plots and popup entry have short transitions. Status updates do not repeatedly animate the page. Reduce motion is available in Settings and the system motion preference is respected. Input drafts, keyboard focus and table scroll survive status/theme updates.

Verification: 56 automated tests passed, the existing 35 core end-to-end checks passed through the unchanged EXE, and native acceptance checked all 15 available pages in Light and Dark, popup/chart rendering, saved preferences, motion and focus behavior. Representative normal text measurements had a minimum contrast of 5.20:1; this is scoped evidence, not a blanket accessibility certification. Screenshots and measurements: examples/appearance-verified/. Existing contest capability limits still apply.

Close and reopen the same project-root MLStudio.exe to load the update. No EXE rebuild is required.

---

# Verified functional status

The contest-focused audit is documented in [docs/CONTEST_AUDIT.md](docs/CONTEST_AUDIT.md). Fifty automated tests and 35 native core end-to-end checks passed, alongside clustering and research acceptance. Fixes cover failure recovery, file preservation, cleaning boundaries, infinity, training limits and reliable interface bootstrap. Deep Learning is explicitly disabled as unavailable. The launcher is still local-development delivery: standalone installation and clean-machine acceptance, trained-model persistence and Deep Learning/GPU are not complete.

---

# Beginner interface & clustering update

Model Lab now offers Classification, Regression and **Clustering — find similar groups** in the task selector. Clustering lets users choose numeric measurements, group count, optional standard scaling and DBSCAN radius/minimum samples. IDs, common outcome names and the currently selected target start unchecked. Supported methods are K-Means, DBSCAN and Hierarchical. Results include a real PCA group plot, group sizes and observed feature means, noise/coverage, internal structure scores, a same-feature method comparison, a K-Means 2–8 group-count exploration and CSV export with group labels. All analysis is exploratory; scores are not prediction accuracy or proof that the groups are useful. K-Means supports up to 10,000 rows; Hierarchical, DBSCAN and comparison up to 3,000. At most 100 selected numeric features. Silhouette uses at most 2,000 deterministic sampled grouped rows; display points are also capped at 2,000. Original data is preserved; changing dataset versions invalidates current clustering results.

The Overview quality card now opens a keyboard-accessible popup with actual issue reasons, severity, evidence, suggestions and a link to the selected Smart Analyzer finding. The duplicated large histogram/scatter/bar section is removed from Overview; all three charts remain in Visual Analytics. The compact dashboard distribution remains.

Beginner presentation uses short task descriptions, numbered clustering steps, collapsed algorithm guidance, advanced validation/feature settings and optional formula/replay explanations. Smart Analyzer places issues before its long cleaning guidance. A tinted workspace, darker borders and text, and soft shadows separate white cards from the background. Critical warnings and disclosure about exported data remain visible.

Verification: 43 automated tests passed (10.92s). Native acceptance covers the quality popup, task switching, clustering comparison/plot/export and stale-result invalidation. Existing research and Dataset Explorer/export/autosave native flows also pass. The existing project-root EXE launcher is unchanged; close and reopen it to load this update. No app distribution was rebuilt.

---

# Current project entry point — pastel UI

Open **MLStudio.exe in this project folder**. It is a stable Windows launcher that runs current `main.py`, `src/` and local `.venv`. After a code/UI edit, close and reopen the same EXE; no PyInstaller rebuild is needed. Keep the project folder and `.venv` together. This development launcher is not a standalone portable distribution. Older distributions under `dist/` are historical snapshots and do not automatically update.

The supplied pastel reference is implemented using local HTML/CSS/SVG with real dataset counters and charts. Dataset Explorer now searches all rows, sorts and paginates, controls column visibility and row selection, profiles all rows, and previews rename, type correction and text row filtering. Each applied operation creates an undoable dataset version. Smart Analyzer provides a transparent completeness/uniqueness health indicator, issue evidence and severity filters, task-specific advice, multi-step cleaning-plan preview, before/after counts and HTML/CSV/PDF health exports. It does not claim that a high health indicator proves valid data or a good predictive model.

Workflow controls include node search, category collapse/expand, DAG auto layout and a clickable minimap. The executable supports the five research tools described below. Settings include pastel/high-contrast themes, optional 60-second autosave after first project save, next-launch storage selection and a configurable research row budget within the hard ceiling. The engine currently supports CPU; selecting GPU is unavailable. Autosave saves the ordinary dataset/workflow project, not the in-memory research session; export a Research Pack to preserve/replay research results.

Verification: 33 automated tests pass; native pastel acceptance covers full-data search, controls, profiles, rename/undo, bulk preview, real HTML/CSV/PDF exports, workflow tools and autosave. Research acceptance covers all five features, final-use lock and exported replay. Acceptance datasets and screenshots under `examples/` are explicitly synthetic, not benchmark performance claims.

---

# ML Studio

The sidebar now uses a compact dataset/workspace dock: clickable filename opens the dataset, real row/column counts and active version remain visible, long filenames use an ellipsis with full-name tooltip, and ML/Business share a horizontal mode switch. Existing import, confirmed removal and source preservation are retained. Light/Dark and narrow-window layouts are checked with synthetic data.

**30 October workbench upgrade:** Prepare data now has six discoverable toolbox shortcuts and a Target Shift Guard: categorical outcome counts/share changes/lost classes, or numeric outcome statistics for regression, accompany the reviewable cleaning receipt. Critical receipt warnings remain visible. Business mode adds **Change drivers** with actual segment contributions between the latest observed periods, measure coverage and CSV/HTML export. Light uses stronger lavender surface hierarchy and readable text/control colors. Workflow animation follows the engine's active step rather than every node. Exact revision profiles/guidance are shared and imported on a worker; large table searches/sorts run in the background with revision/query guards and cached bounded pages. **472 tests / 14 existing warnings pass**, along with 11 current native workflow checks, 96 existing ML/Business layouts and six new driver layouts. Source preservation remains mandatory. This is a verified increment; installer/clean-machine acceptance, cancellation/recovery and remaining scale budgets still gate public release.

**Cleaning Impact Receipt:** Prepare data → preview a manual cleaning operation to see measured row retention, signed missing/duplicate changes, selected-column distinct counts, data-loss cautions and training-fold advice together. Export the unapplied receipt as JSON through the native save dialog. Counts are exact for the active preview; they are not a model-quality score. No source data is changed by review/export. This extends existing before/after tools; [Orange also supports preprocessing previews](https://orangedatamining.com/widget-catalog/transform/preprocess/) and [Weka provides preprocessing filters](https://ml.cms.waikato.ac.nz/weka/gui_explorer.html). The differentiator here is a compact review of measured benefits and costs, not a claim of exclusive functionality across every competitor extension.

Source-folder housekeeping: reusable tests and acceptance tools are retained; generated fixtures, reports and duplicate historical screenshots have been removed. See the [verification-record policy](examples/README.md). Use `build/acceptance/` for new temporary runs.

30 October folder cleanup also archives obsolete `dist/MLStudio` / `dist/MLStudio-Guided` packages, duplicate test environments and compilation caches outside the checkout. The root launcher, `.venv`, source, current release candidate, installer/diagnostic inputs, large-data fixtures and offline wheel cache remain available. Root-EXE startup/relaunch and six native model/prediction checks pass after cleanup.

A Windows desktop application for local tabular machine learning, with a custom HTML/CSS/JavaScript interface embedded inside the EXE using Qt WebEngine and QWebChannel. No browser window or local HTTP server is required. Development release **0.4.0**; this is an incremental implementation of the master specification, not the completed product.

## Run

The verified environment is Windows x64 and CPython **3.14**. The installed `python` Windows Store alias may not work; use `py` or the explicit virtual environment executable.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/lock-windows-py314.txt -r requirements/core.txt
.\.venv\Scripts\python.exe main.py
```

Initial dependency installation requires internet access, or a predownloaded wheelhouse. Application operation requires no network. No datasets are uploaded; no telemetry or cloud services are included. Python 3.12/3.13 are not tested against this lock. On 17 November, the updated 46-pin lock installed into a fresh environment from the retained wheelhouse with `--no-index`; `pip check` passed and all 44 focused Code Lab/UI tests passed. The current development environment passes 550 tests. This does not establish clean Windows installer acceptance.

## Working features

- CSV import with delimiter detection and encoding, header, delimiter and decimal overrides. A 250 MB input limit prevents accidental oversized imports.
- Virtual dataset table, schema summary and background import/analysis.
- Rule-based missing, duplicate, constant, whitespace, category consistency, mixed numeric, cardinality, IQR outlier, skewness and numeric correlation findings. Findings include methods, evidence, recommendations and risks.
- Cleaning preview and explicit Apply, in-memory version undo/redo, cleaned-copy CSV and transformation-log export. Original source export is blocked.
- Histograms, box plots, scatter, correlation, missingness and category charts, labeled with their row limit.
- Twenty-two supervised methods, training-only sklearn preparation, deterministic holdout metrics, baselines, balanced/macro/weighted metrics, per-class reports and ROC-AUC when available. Advanced research provides configurable random/group/time CV and a reserved final partition. Small fixed training-only grid search exists; randomized and group/time-aware search are pending. Comparison does not establish an unbiased winner.
- Numeric K-Means, DBSCAN, hierarchical clustering and PCA; these are explicitly exploratory full-dataset operations.
- Modern dashboard, searchable data preview, column-profile cards, evidence panels, before/after cleaning modal, metric cards, confusion-matrix heatmap, comparison table, history details, reports and settings. Dashboard numbers come from local application state.
- Drag-and-drop reactive workflow with 42 real node types, typed connections, properties, graph undo, zoom/fit, waiting/errors and caching. Dataset/cleaning/preparation/training/charts/clustering/join/summary nodes compute real outputs. Revision/cache and legacy-executor correctness gaps remain open in the engineering audit.
- SQLite experiment history, skops trained-model save/open, schema-reviewed predictions, JSON projects and HTML/CSV/PDF health exports. Current projects embed the original frame and replay approved operations while preserving import settings, preparation and graphs. Independent workflow input files still depend on their paths. Boundary integer/provenance and research timestamp fidelity require the audited repairs.
- Python Code Lab in the left navigation: editable code and Markdown cells, asynchronous Run/Run all, shared Python variables, visible text/errors/DataFrame/Matplotlib outputs, and Jupyter `.ipynb` import/export. pandas (`pd`), NumPy (`np`), Matplotlib (`plt`), ML commands (`ml`), SciPy, scikit-learn, Seaborn and Statsmodels are available in the local kernel.

## Usage and correctness

Import CSV, inspect Dataset Explorer, and review Smart Analyzer findings. Select an operation and column, preview proposed rows, then Apply. Undo returns to the prior version; export writes a separate CSV. Exploratory full-data imputation is blocked before model evaluation; undo it and let the training pipeline handle missing values.

In Model Lab select a target and compatible algorithm, then train. Classification uses stratification; insufficient per-class rows produce an error. Regression targets must be numeric. Model comparison is exploratory: repeated selection on the same holdout biases its estimate. Use independent final evaluation data after choosing a model. Clustering ignores nonnumeric columns and reports this in its protocol.

Prediction validates required feature names and numeric convertibility; the prediction workspace supports explicit column mapping and review of extra columns. Trained models can be saved/opened as versioned skops bundles; no untrusted pickle/joblib files are loaded. Manifest completeness and dtype/category-drift checks need the hardening described in the audit. Model probabilities are estimates, not guaranteed calibrated confidence.

### Python Code Lab

Open **Code Lab** from the left navigation. Add Python cells or Markdown notes, run one cell or the notebook from top to bottom, and use Shift+Enter in a code cell. Cell variables persist in a dedicated local Python process until Restart kernel. `pd`, `np`, `plt` and `ml` are available; SciPy, scikit-learn, Seaborn and Statsmodels are pinned in the local environment and can be imported normally. Other installed Python packages can be imported too. When a dataset is loaded, **Insert source CSV read code** puts a `pd.read_csv(...)` example into the active cell; it reads the original source file, not the workspace’s unapplied cleaning changes.

Open **ML data-preparation commands** for insertable examples: `ml.drop_column`, `keep_columns`, `fill_missing` (mean, median, mode, constant, or automatic numeric/category handling), `drop_missing_rows`, `replace_values`, `rename_column`, `remove_duplicates`, `normalize` (minmax, standard, robust), `convert_type`, `one_hot_encode`, `cap_outliers`, `drop_outliers`, and `log_transform`. Each transformation returns a new DataFrame, so assign it back, for example `df = ml.fill_missing(df, "age", strategy="median")`. These notebook transformations are not part of ML Studio’s fold-fitted training pipeline; use the built-in training preparation settings for leakage-safe model evaluation. The helpers do not modify ML Studio’s active dataset or original CSV. `ml.help()` prints the command reference. Invalid command names, columns and options offer a relevant spelling suggestion; when it can safely identify the exact typo in a call, it also previews corrected code.

Use `df = ml.map_values(df, "RainTomorrow", {"No": 0, "Yes": 1})` for explicit category-to-value encoding. Missing values stay missing. Any non-missing category omitted from the mapping raises an error by default, listing the unexpected labels; pass `unmatched="keep"` or `unmatched="missing"` only when that behavior is intended. This command also appears in the insertable Code Lab guide.

For recognizable Python name/attribute/import spelling errors, missing imports for common scikit-learn symbols and library aliases, known missing packages, `pip install` commands typed into a Python cell, a missing colon after a block statement, and ML command typos, Code Lab shows a correction or a package install/rebuild step before the collapsed technical traceback. Preview the code and click **Use suggestion** to put an import in the editor. It never installs or runs corrected code automatically. Suggestions are deterministic hints, not general autocomplete or a Python language server; unknown errors still show the traceback and a short place to start checking.

Code Lab opens and saves standard Jupyter notebook version 4 files. Import never executes code and discards imported saved outputs; run cells to regenerate them. Notebook source is limited to 100 cells and 1 MB total; input/output files are limited to 8 MB. Displayed DataFrames are bounded to 40 rows × 14 columns, and plot images/text outputs have explicit size limits. Python runs in a separate process so a crash or `sys.exit()` does not close the IDE. Cancelling a running cell terminates that kernel and clears its variables; cancelling an installation stops pip.

This is an embedded Python notebook workflow, not a complete JupyterLab distribution: there is no autocomplete, syntax highlighting, IPython magic/shell command support, or notebook project autosave. The **Add a Python package** panel installs one plain package distribution name into the source app’s active Python environment; version pins and URLs are not accepted. It may use the configured package index and needs internet unless the package is cached. The portable frozen build cannot change its bundled Python environment at runtime; add dependencies to the pinned build and rebuild it. Save `.ipynb` files explicitly. Python cells and installed packages are user-controlled code and run with the current Windows account’s file and network permissions; ML Studio does not sandbox them. The desktop application itself has no cloud requirement, but notebook code and explicit package installs may access a network. Install and run only code you trust.

## Architecture

`src/mlstudio/desktop.py` hosts the embedded presentation, an explicit command bridge, and external-request blocking; `src/mlstudio/web/` contains all local HTML/CSS/JS assets. `app.py` retains the Qt controller, native file dialogs and background workers; `data.py` handles CSV and versioned transformations; `analyzer.py` contains deterministic findings; `training.py` owns estimators and evaluation; `workflow.py` owns restricted graphs; `storage.py` owns SQLite; `report.py` produces escaped offline HTML. Workflow/project files cannot execute code. Code Lab is the explicit user-triggered exception: it launches a separate local Python process and should only run code the user trusts.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

The tests cover core loading errors, findings, immutable original data, undo/redo, graph ports/cycles/order/execution, training metrics, training-only imputation statistics, offline core training, SQLite, escaped reports and offscreen Qt navigation. See DEVELOPMENT_STATUS.md for actual results and limitations.

Runtime smoke test (uses explicitly synthetic fixtures, writes only to the chosen output directory):

```powershell
$env:QT_QPA_PLATFORM='offscreen'
.\.venv\Scripts\python.exe main.py --smoke-test examples/source-smoke
# After packaging:
.\dist\release-candidate-2026-10-29\MLStudio-Research\MLStudio.exe --smoke-test build/acceptance/packaged-smoke
Remove-Item Env:QT_QPA_PLATFORM
```

The check exercises Qt startup, CSV loading, analysis, model training, schema-validated prediction, chart rendering and HTML export, then writes `result.json`. Offscreen checks do not substitute for interactive Windows acceptance.

Manual Windows acceptance checks:

1. Run the app; visit all eleven sections and check keyboard shortcuts.
2. Import your CSV with missing/duplicate rows; verify the preview and issue evidence against the file. Try preview-row search and Column profiles.
3. Preview trimming, cancel, then apply; undo/redo and export a separate copy. Verify the input file is unchanged.
4. Choose a target and train; inspect real metrics and history. Try an invalid target and confirm a clear error.
5. Drag nodes from the library, or use Starter pipeline. Click a node output and then a compatible input; select nodes to inspect properties, delete/disconnect and undo. Validate and run. Try an invalid connection. Use zoom and fit.
6. Save a project, close and reopen it; confirm versions/settings/workflow reconstruct. Modify a copy of the referenced CSV and verify reopening rejects its changed fingerprint.
7. Draw charts, export HTML/logs and predict a CSV with exactly the expected features.
8. Repeat with networking disabled. This clean-machine offline acceptance remains pending.

## Packaging

```powershell
.\.venv\Scripts\python.exe -m PyInstaller packaging/mlstudio.spec --noconfirm
# With Inno Setup installed:
ISCC packaging/installer.iss
```

The spec bundles Qt WebEngine, WebChannel, renderer resources and the local web assets; it excludes unused Qt WebEngine Quick, torch and test packages. The installer uses a user-writable per-user install directory and provides uninstall. User metadata is stored outside the installation. Packaging does not establish clean-machine compatibility: verify startup, CSV import, fitting, charts and reports on a clean Windows VM with networking disabled before distributing. Inno Setup is not currently available on this machine.

The earlier 0.1.0 native-widget build passed its native Qt smoke test. Version 0.2.0 additionally has a native embedded-UI acceptance check; see DEVELOPMENT_STATUS.md for final packaging verification and size. Inno Setup compilation and clean-machine acceptance are pending; the installer script's configuration has not been verified by an actual installation.

Qt uses the ICU API supplied by supported Windows versions. The build spec excludes unrelated `icuuc.dll`/`icudt78.dll` files that PyInstaller otherwise picks up from the development runtime's Poppler directory. The initial packaged smoke test exposed this DLL collision; excluding the conflicting ICU fixed startup and allowed the packaged smoke test to pass. Do not copy unrelated scientific-tool DLLs into the executable directory. Keep the entire `dist/MLStudio-Guided` directory together; this is an onedir build, not a standalone single-file executable.

## Limitations

Use the [engineering audit](docs/ENGINEERING_AUDIT_2026_10_28.md) for current limits and confirmed bugs. Missing capabilities include randomized/group-aware/time-aware tuning, cancellation, durable per-node execution logs, SHAP, full competitor/add-on coverage, large-data streaming and current installer/clean-machine offline acceptance. Some preview/profile/chart/hash/prediction work is synchronous, and undo stores full in-memory copies. Independent node CSVs and in-progress research sessions are not embedded in ordinary projects. Configurable research CV, small grid search, skops models, portable workspace snapshots, incomplete reactive graph saving, health PDF export and optional autosave already exist within their documented bounds.

## Embedded UI acceptance check

```powershell
.\.venv\Scripts\python.exe main.py --ui-smoke examples/modern-acceptance
# Run against the packaged EXE after building:
.\dist\release-candidate-2026-10-29\MLStudio-Research\MLStudio.exe --ui-smoke build/acceptance/modern-packaged
```

This runs the real embedded page and command bridge with isolated, clearly synthetic acceptance data. It checks WebEngine startup and offline assets, cleaning preview/apply/undo, workflow creation and execution, real training, six-model comparison and chart display; screenshots of all sections and `result.json` are saved in the specified directory. It does not load test data during normal startup or write these test experiments to your personal history. The web renderer uses an off-the-record Qt profile, a restrictive Content Security Policy, an external-request interceptor and an explicit Python command allowlist.

## Guided CSV workflow (0.3.0)

Normal CSV import no longer displays an options dialog: choose a file and it loads with automatic delimiter detection and UTF-8/BOM defaults. Advanced import settings are a separate opt-in action for alternative encodings, headers and decimals. After loading, Overview displays a histogram, scatter plot (when two numeric fields exist) and top-ten category bar chart automatically. The charts use a deterministic sample of at most 2,000 rows; sample size is labeled. Column selectors update the charts. Full chart studio remains available.

Smart Analyzer now includes a dataset-specific preprocessing plan: observed evidence, reasons, risks, and individual Preview buttons for supported cleaning. Training-only imputation, one-hot encoding and scaling are explained and already performed safely inside model pipelines. Choose the prediction target yourself; it is intentionally not guessed from column order. Choose classification for class labels or regression for numeric amounts. Model Lab explains algorithm assumptions, dataset dimensions and tradeoffs. After comparison it identifies observed leaders using weighted F1 for classification or RMSE for regression, handles ties, explains score gaps and states validation limitations. These are deterministic rules and observed metrics, not an AI oracle or proof of why a model performs better. CV/hyperparameter optimization remain future work.

This 0.3.0 section describes historical behavior. Use the project-root `MLStudio.exe` for current source; old shortcuts are archived and frozen distributions are historical snapshots.

## Research tools (0.4.0)

Five connected research aids are now available in the sidebar:

1. **Safety Advisor**: choose the outcome and task, random/stratified, group or chronological validation; choose entity/time columns, explicit feature exclusions, 2–5 folds and 1–3 repeats. Findings cover target copies/strong association, potential subject/time columns, future-information names, imbalance, rare classes and duplicates. These are review prompts, not proof of leakage.
2. **Impact Lab**: compare numeric median + scaling, mean + scaling, median without scaling and median with missing indicators on identical development folds. Categorical imputation/encoding remain fixed. Observed paired fold deltas and runtimes are shown; raw data is unchanged.
3. **Reliability**: sequential CPU repeated CV on development rows, sample SD, per-fold scores, baseline scores, paired score gaps and runtime. Classification uses macro F1 (other fold metrics include balanced accuracy); regression uses RMSE. Group splits preserve entities; time splits preserve ordering and timestamp ties and use one forward pass. Roughly 20% is reserved before any research CV; group/time proportions can differ.
4. **Error Detective**: explicitly choose one final candidate after development experiments, acknowledge the final-use lock, then inspect actual held-out predictions, errors, class/missingness/category/numeric slices and feature records. Groups below 20 samples are labeled small. UI tables show up to 200 rows from a 1,000-record diagnostic preview. Subsequent model revision requires new external final data.
5. **Research Pack**: ZIP export of the active CSV, typed frame JSON, exact splits, configuration, package versions, metrics, transformations/provenance and runnable Python source. It contains potentially sensitive data and original paths; export is local. Replaying validates fingerprints and compares recorded metrics (tolerance 1e-9; timings need not match).

Final-test use is locked within a research session. An SQLite exposure audit keyed to the original file's content persists across restarts and dataset versions; new sessions on previously exposed data require explicit acknowledgement and carry an exploratory warning. This is a practical audit, not a guarantee: editing a source file or importing a related extract cannot make reused observations independent. Existing Model Lab holdout experiments remain exploratory and are separate from the research study; do not treat a research final estimate as independent if earlier decisions used its outcomes.

Research limits: 20–20,000 rows, at most 200 columns, an encoded dense-data budget of five million cells and at most 50 one-hot categories per feature. Invalid/rare labels, missing groups, ambiguous numeric timestamps and infinite inputs fail clearly. Jobs run in the background, with fold progress. Cancellation is not yet available.

Recommended demo: Import → Safety Advisor (select target, exclude IDs, choose split) → Reliability → Impact Lab → choose one final candidate → Error Detective → Research Pack. Current study state/estimators are in memory; run summaries are retained in SQLite. Export the Research Pack before closing if you need complete replay. Ordinary project JSON does not yet restore an in-progress research session.

```powershell
.\.venv\Scripts\python.exe main.py --research-smoke examples/research-source-acceptance
.\dist\MLStudio-Research\MLStudio.exe --research-smoke examples/research-packaged-acceptance
```

Use the project-root `MLStudio.exe` for current source. Inno Setup scripts target 0.4.0; a current installer build and clean-machine offline acceptance remain pending.
# Expanded preparation and model coverage

Visuals is now a main option below My dataset, combining charts and questions. The new reactive Workflow canvas offers a left-hand step library, round drag/drop nodes, typed arrows, automatic connected-step execution and click-to-inspect output. See [workflow usage, safety and verification](docs/REACTIVE_WORKFLOW.md).

Latest student upgrade: redesigned Home, inspectable holdout mistakes and binary ROC, baseline/balanced metrics, held-out input explanation, prediction CSV mapping/probability preview/export and single-record prediction. Exact numeric project snapshots and model-only inference are repaired. See [student upgrade and acceptance coverage](docs/STUDENT_UPGRADE.md).

The Orange/Weka audit repairs add reusable trained-model bundles, shared preparation in Advanced evaluation, selectable comparisons, small training-only parameter search, scatter-to-row selection and portable project snapshots. See [repair details and verification](docs/AUDIT_FIXES.md). The root EXE remains the development launcher; `dist/MLStudio-Research` is the separate bundled Windows distribution and must be copied as a whole folder.

Prepare data now includes numeric/category imputation, Min–Max normalization and other scale choices, missing flags, discretization, constant input removal, F-test selection and PCA, fitted inside training rows. The model registry contains 22 supervised methods. See [feature coverage](docs/FEATURE_COVERAGE.md) for controls, limits and remaining Orange/Weka gaps; complete parity is not claimed.


## Latest startup and workflow update

The [28 October competitor coverage audit](docs/COMPETITOR_COVERAGE_2026_10_28.md) adds dense Weka ARFF exchange, association-rule mining, held-out classification/regression diagnostics and Merge/Concatenate/Group/Pivot workflows. The library has 42 working steps. New deeper tools live under More tools and My results. Complete Orange/Weka/add-on parity is not claimed.

The project-root EXE shows a native splash where Data, Prepare and Model tiles fly into place; it stays visible at least five seconds and fades after the workspace is ready. The app footer status bar is removed. Launch timing, animation frames and repeat-launch activation are verified. Import CSV nodes require an explicit file/workspace choice, circles are 56px, and the library contains 42 working steps with independent file sources. See [startup and workflow expansion](docs/STARTUP_AND_WORKFLOW_EXPANSION.md) for tools, verification and remaining limits.

## Unified workspace and preparation evidence

Home and My dataset are merged into Workspace. Compact data checks, background preparation comparisons and a baseline-aware result brief retain the detailed tools behind focused controls. See [unified workspace](docs/UNIFIED_WORKSPACE.md) for behavior, screenshots and the latest 236-test verification.
