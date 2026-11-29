# ML Studio architecture and redesign coverage

## Desktop application

ML Studio runs locally with Python, PySide6 and an embedded Qt WebEngine view. `desktop.StudioBridge` publishes JSON snapshots and validates UI commands. The browser loads packaged assets. It does not act as the application server. The existing native controller supplies Qt file dialogs, background jobs and lifecycle events. The standalone package includes its Python runtime.

The Machine learning sidebar exposes **Home, Data, Explore, Preprocessing, Model Lab, Evaluation and Workflow**. **Settings** is next to the theme switch. Specialist actions live in module toolbars and the tool finder, including Code Lab and the optional installed Weka and Orange workbenches. Business analysis has its own mode.

| Service | Implementation and boundary |
| --- | --- |
| Dataset import and identity | `data.load_csv` is the compatibility entry point for CSV, TSV, ARFF, Excel (`.xlsx`, `.xlsm`) and scalar JSON records. Workspace import offers a worksheet picker for multi-sheet Excel files and stores the chosen sheet in the project. `DatasetVersions` retains the source and revision history. Project snapshots embed data and replay transformations. |
| Profiling and table | `analyzer.profile` computes per-revision statistics. `table_query` searches and sorts data in a worker. Home shows the active dataset overview. Data shows a paged record table, a column profile and the outcome selector. Identifier, date and text hints do not silently change data or drop model inputs. |
| Dataset pipeline | `dataset_recipe` validates a versioned recipe and previews a prefix or a complete plan. `Transformation` applies the same operations during preview, commit and project replay. A complete preview binds to the active revision and recipe. Apply records a single change and uses existing dataset undo and redo. The editor also tracks undo and redo of draft settings. |
| Model preprocessing | `training_prep` validates shared preparation settings. `training.build_pipeline` builds scikit-learn preprocessing and learner steps. Evaluation calls `fit` only on training rows, including within folds used for ranking and search. Features derived from class labels are refused by the dataset recipe. Learned edits applied to the full dataset trigger the existing evaluation guard. |
| Visual exploration | `dataset_visuals`, `visual_requests` and `explore_charts` produce plots from real records, with evidence tables. Scatter brushing checks all active records. Density and large plots declare their sampling rules. |
| Models and evaluation | `training.ALGORITHMS` supplies supervised learners to the model chooser and Workflow. `clustering` is shared between both surfaces. `association` shares rule calculation across Apriori and FP-Growth. Model Lab applies the project's saved random, grouped or chronological validation design to its holdout and tuning folds. Split columns are excluded from model inputs. `research` owns repeated validation with an independent reserved test. |
| Persistence | `storage.Store` maintains SQLite experiment history and local recent files. `model_io` validates versioned skops bundles and estimator types. `project_data` stores portable dataset snapshots. `workbench_files` reads and writes versioned recipe and graph definitions using atomic replacement. A loose graph contains the structure and settings. Reconnect file inputs when opening it. Use a project to retain embedded file inputs. |
| Workflow | `workflow.Graph` validates typed connections and cycles. `flow_engine` calls shared services and caches outputs based on node settings, inputs and dataset revision. `flow_controller` coordinates background execution. Evaluation nodes consume the fitted result, including its recorded holdout evidence. |

## Delivered in the redesign

- **Home and Data.** Real recent projects, datasets, workflows and models, plus experiment history. Excel and JSON share the existing import path. Data exposes row/table tools, column statistics, supported type conversions, an outcome selector and numeric distribution shortcuts. Dataset pipeline steps cover selecting, removing and reordering columns. Workflow retains the existing join, concatenate, grouping, pivot and sampling tools.
- **Preprocessing.** Searchable catalog, ordered pipeline and step settings with before/after previews. Includes cleaning, scaling, deterministic row shuffling, ordinal and frequency encoding, K-means binning, numeric arithmetic, safe log and square root, percentile rank, Yeo–Johnson and date parts. Model preparation adds fold-fitted mutual information and chi-square ranking, truncated SVD, Gaussian random projection and configurable K-means bins.
- **Explore.** Added line, area, density, violin and two-component PCA. Existing scatter selection, histogram, box plot, bar chart, correlation and missingness map are retained.
- **Model Lab and Evaluation.** Added Linear SVM, MiniBatch K-Means, OPTICS, Gaussian Mixture, Mean Shift and Spectral Clustering. Apriori and FP-Growth share typed transaction preparation and rule metrics. Current models can be named and saved with their metadata. Evaluation exposes recorded holdout results, diagnostics, cross-validation and validation design. Added holdout adjusted R², MAPE, explained variance, average precision, log loss, MCC and kappa. Adjusted R² and MAPE report unavailable when their inputs cannot support them. The current search budget is six randomized trials across three training folds for one parameter.
- **Workflow.** Existing drag/drop, typed branching, project persistence and analysis are retained. Added loose workflow definitions, node copy/paste and redo, clustering through the shared registry, and Association rules, Confusion matrix and binary ROC evidence nodes. Cross-validation uses Research for shared development folds. Split data exposes separate Training and Test outputs. Fit model uses the same input validation and preprocessing as holdout learners and fits on all connected training rows. Prediction and External evaluation select a model and table through named ports. Legacy edge pairs still load and new links record their port names. External evaluation uses the fitted model without refitting on test rows.

## Remaining coverage

- **Data.** Workbook sheet selection for external Workflow sources, legacy `.xls`, nested JSON and a persistent role schema richer than outcome plus input exclusions.
- **Preprocessing.** Composable fold-fitted recipes, stemming and n-grams, per-column imputation and numeric scaling, class rebalancing, ReliefF/RFE and further supervised selectors, custom bin boundaries and additional projections. The training plan supports per-column category encoding and word TF-IDF. Existing dataset recipes and the model preparation plan have different fit boundaries.
- **Explore.** Linked selection across chart types, class coloring, faceting, pair and mosaic plots, dendrograms and nonlinear embeddings.
- **Model Lab and Evaluation.** Polynomial regression, a named model registry beyond local recent files, options such as class weights, leave-one-out, learning and validation curves, and Bayesian search. Cross-validation currently reports its existing fold metrics. Additional metrics described above apply to holdout runs.
- **Workflow.** A version-checked saved-model input, multiple fitted models per evaluation, and configurable chart nodes for the full Explore inventory.

Next implementation priority is to extend the training plan with per-column imputation, ordered fold-local transforms and train-only sampling. Model Lab, Cross-validation and Workflow training share the fit contract.

## Implementation files

| Area | Files added or changed in this redesign |
| --- | --- |
| Shell and integration | `web/studio_shell.js`, `web/studio_shell.css`, `web/index.html`, `web/studio.js`, `web/student.js`, `web/workspace_polish.js`, `web/tool_finder.js`, `desktop.py`, `app.py` |
| Data, recipes, files | `data.py`, `analyzer.py`, `storage.py`, `dataset_recipe.py`, `feature_transforms.py`, `preprocessing.py`, `workbench_files.py`, `web/dataset_recipe.js`, `web/preprocessing.js`, `prediction_controller.py` |
| Charts, learners and evaluation | `explore_charts.py`, `dataset_visuals.py`, `training.py`, `training_prep.py`, `model_settings.py`, `model_io.py`, `clustering.py`, `association.py`, `web/dataset_visuals.js`, `web/comparison_tools.js`, `web/beginner.js`, `web/audit_fixes.js`, `web/prep_advanced.js` |
| Workflow | `flow_engine.py`, `flow_controller.py`, `workflow.py`, `web/flow_canvas.js` |
| Dependencies and verification | `requirements/core.txt`, `requirements/lock-windows-py314.txt`, `tests/test_studio_redesign.py`, `tests/test_workspace_visuals_ui.py`, `src/mlstudio/audit_fix_smoke.py` |
