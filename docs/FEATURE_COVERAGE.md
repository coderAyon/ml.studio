# ML Studio feature coverage — 26 October 2026

For the latest native, installed-tool and notebook coverage, see the [Weka, Orange and Jupyter workbench audit](WORKBENCH_PARITY_AUDIT.md).

## Native and installed tools, 24 November 2026

| Task | ML Studio | Installed desktop workbench on Windows |
| --- | --- | --- |
| Train and compare tabular models | 26 supervised methods including SGD and a feed-forward MLP for each task. Native comparisons share holdout rows. | Explorer offers Weka's installed classifiers, including J48. Experimenter supports experiments over multiple datasets. |
| Prepare data and build a workflow | 61 registered node types, including 26 dedicated learner nodes, data filters, joins, preparation and evaluation. | KnowledgeFlow opens Weka's component library. Orange Canvas exposes its own widget registry and installed add-ons. |
| Use specialist tools | Find a tool searches native destinations and the workbench entry. | GUI Chooser exposes Weka's additional applications and package manager. Workbench supplies the installed perspectives. |
| Exchange data | Export a local snapshot with a chosen outcome or open the external tool empty. Bring a saved CSV or dense ARFF back through the normal importer. | Explorer and Workbench receive ARFF with the outcome last. Orange receives a typed TAB file with an explicit class role and a connected Data Table. |

ML Studio hosts the installed programs in their own processes. Native project files, model histories and notebook environments are independent of those programs. Save Weka and Orange experiments using their own controls. Auxiliary dialogs can open as separate windows. Returning to ML Studio keeps the tool session available. Closing ML Studio returns a live workbench to the desktop.

Dataset copies are stored under `workbench-data` in the app storage folder. Low-cardinality text (up to 100 observed values) is mapped to categories. Higher-cardinality plain text stays a string in Weka and becomes a metadata field in Orange. Orange's text reader reserves values such as `NA` and strips outer whitespace. ML Studio reports an incompatible input when those rules would change a literal label. Additional packages and widgets depend on the user's installed versions. [Weka documentation](https://waikato.github.io/weka-wiki/documentation/) · [Orange widget catalog](https://orangedatamining.com/widget-catalog/)

**Current audit (28 October 2026):** [Competitor coverage and gap repairs](COMPETITOR_COVERAGE_2026_10_28.md) documents dense ARFF, association rules, held-out diagnostics, two-input table workflows and the remaining differences. The historical gaps below are not the current inventory.

**Current reliability update (27 October 2026):** See [WORKSPACE_RELIABILITY_AUDIT.md](WORKSPACE_RELIABILITY_AUDIT.md) for the cross-dataset repairs, current limits and 205-test verification. The inventory below includes historical limitations that have since changed.
**Update:** The subsequent [audit repairs](AUDIT_FIXES.md) add model save/load, shared Advanced preprocessing, selectable comparison, bounded parameter search, scatter row selection and portable project snapshots. The original inventory below is a historical snapshot; use the repair document for these changed limitations.

This is an implementation inventory, not a claim of complete Orange or Weka compatibility. Their widget/filter catalogs include many specialist tools and extensions. No usability superiority or benchmark superiority has been established.

## Direct preprocessing toolbox — 23 November 2026

The Prepare data page now exposes the following **active-dataset** operations in a grouped toolbox. Each uses a before/after preview and an undoable dataset version; the source CSV is retained.

| Group | Operations |
|---|---|
| Scale and restore | Min–Max to 0–1, standard (mean 0 / population standard deviation 1), robust (median / IQR), max-absolute, and inverse scaling from the latest saved scaler parameters |
| Represent features | Quantile or equal-width discretization, 2–50 bins; one-hot encoding for category/Boolean columns, including an explicit missing category |
| Feature quality | Seeded row shuffling, remove a feature at a chosen missing-rate threshold, remove a constant feature |
| Filter records | Inclusive numeric range with optional lower and upper limits, optional missing rows, preview and undo |
| Clean data | Fill missing; remove missing rows or duplicates; trim/lowercase/convert values; rename/filter/drop columns; replace infinity; IQR cap or outlier-row removal |

Direct transformations operate on all active rows for immediate inspection. Imputation, scaling, discretization, category vocabularies, sparse/constant checks and IQR caps fitted this way may use holdout rows; the evaluation guard asks for an explicit exploratory-training acknowledgement until those transformations are undone. Prefer the training-only plan for reported predictive performance. The safe plan has its own training-fold implementations (including L1/L2 row normalization, KNN fill, missing flags, F-test and PCA); it does not rewrite the table.

Embedded desktop tests cover selected-method fills, reversible scaling, range filtering, stale preview invalidation, feature selection and fitted preprocessing. The current full-suite and layout results are recorded in [Development status](../DEVELOPMENT_STATUS.md).

Known scope limits: no complete catalog parity with Orange or Weka, no automatic inverse for discretization/one-hot/removal, and no multi-column direct transform selector yet. The training-only plan supports minimum-frequency category grouping and percentile transforms. Text vectorization, date feature extraction, resampling/balancing and many supervised filters remain outside this direct toolbox. One-hot encoding currently refuses over 100 distinct nonmissing levels to avoid uncontrolled width.

Official references consulted:
- [Orange Preprocess](https://orangedatamining.com/widget-catalog/transform/preprocess/)
- [Orange widget catalog](https://orangedatamining.com/widget-catalog/)
- [Weka attribute filters](https://weka.sourceforge.io/doc.stable/weka/filters/unsupervised/attribute/package-summary.html)
- [Weka Normalize](https://weka.sourceforge.io/doc.stable/weka/filters/unsupervised/attribute/Normalize.html)

## Available training preparation

Open **Prepare data → Change training preparation or exclude feature columns**. Extra options are folded under **More preparation**. Click **Save training plan**, then train from **Train & compare**.

| Task | Implemented choices |
|---|---|
| Numeric missing values | Median, mean, most frequent, chosen constant, KNN |
| Category missing values | Most frequent or chosen label; automatic one-hot encoding |
| Numeric scales | Standard, robust, Min–Max, max absolute, L1/L2 numeric-row normalization, unchanged |
| Missing flags | Flags for numeric columns missing during fitting |
| Outliers | Keep or training-only IQR capping |
| Discretization | Uniform/quantile bins, 2–20 groups |
| Feature reduction | Constant input removal, supervised F-test selection, PCA |
| Input control | Explicit exclusions; outcome cannot be excluded or imputed |
| Evidence | Actual prepared input names/count, learned fixed fill values and pipeline steps in model results |

Learned operations fit only on training rows and are reused on held-out/prediction rows. They do not rewrite the CSV. The plan applies to simple training, its three-method comparison and workflow training. Advanced research experiments retain their separately declared fold preparation; this page does not silently override it.

Min–Max uses training extrema; future values may exceed 0–1. KNN filling uses original numeric measurements before scaling (up to 2,000 rows / 50 numeric inputs); differently scaled measurements can distort its neighbor distances. L1/L2 normalize the numeric block per row, not encoded categories. Missing indicators also pass through selected numeric binning/scaling. PCA uses all retained encoded inputs and changes feature axes. F-test is association, not causal importance. All-constant removal and invalid PCA dimensions return errors rather than claiming successful fitting.

## Models

10 classification methods: Logistic Regression, Random Forest, Decision Tree, KNN, SVM, Naive Bayes, Extra Trees, Gradient Boosting, AdaBoost, baseline classifier.

12 regression methods: Linear Regression, Ridge, Random Forest Regressor, Decision Tree Regressor, SVR, Extra Trees Regressor, Gradient Boosting Regressor, AdaBoost Regressor, KNN Regressor, Lasso, Elastic Net, baseline regressor.

Baseline models provide a simple reference; no method is automatically claimed best. Simple comparison still runs three starting methods on a shared holdout, not all 22 methods. Advanced validation remains available for stronger evaluation.

Existing tools also include numeric clustering, editable dataset inspection, cleaning preview/apply/undo, histogram/scatter/box/bar/correlation views, outlier evidence, guided training, repeated validation, error inspection and research exports. These are bounded implementations, not replacements for every Orange/Weka widget.

## Remaining gaps

- Complete Orange widget/add-on coverage (including text/image/domain workflows), interactive linked plot brushing and Weka filter/classifier catalog parity.
- Association-rule mining and a general hyperparameter search interface.
- Applying every new preparation choice to the separate advanced research variant engine.
- Persisting fitted session model bundles, Deep Learning/GPU, standalone clean-machine installer acceptance.

## Verification

`python -m pytest -q`: **141 passed**. Includes every registered supervised algorithm, all numeric fill and scale choices, category constants, flags, discretization, feature selection/PCA, prediction schema, training-only fitted statistics, project reopening and existing regression coverage. Synthetic fixtures are acceptance data, not evidence of real-world model quality.

Native desktop acceptance: `python -m mlstudio.preparation_smoke` verifies control availability, saved KNN/Min–Max/missing-flag/F-test settings, task-specific algorithm lists, an actual trained model using those settings, displayed fitted input evidence and unchanged active data. Evidence: `examples/preparation-verified/result.json` and screenshots.

Root `MLStudio.exe` remains the same stable source launcher. Reopen it to load source changes; the local environment is still required.
