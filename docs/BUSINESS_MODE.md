# Business analysis workspace

Choose **Business analysis** in the sidebar to work on the active dataset offline. Choose **Machine learning** to return to the preceding ML page. Workspace shows the dataset name, dimensions and remove action.

## Use it

1. Import a CSV, TSV, Excel, dense ARFF or JSON dataset, or open a saved project. **Overview → Calculate overview** starts with a record count.
2. In **Report setup**, choose a calculation and a measure. For revenue and profit, choose **Sum** and select the revenue and cost columns. Set an optional customer ID to count distinct customers. Applied results appear alongside the settings.
3. Open an analysis and apply its settings there. **Segments & Pareto** ranks groups. **Time trends** chooses a date column and calendar interval. **Change drivers** has its own grouping field, date and interval. **Pivot table** has independent row and column fields. **Targets & what-if** accepts a target and percentage change. Edits on another page stay in draft until applied there.
4. **Drill-down** filters matching records across the report. Add or remove conditions and click **Apply filters**. A filter with zero matches clears the previous rows and returns an empty report. Selecting a segment bar applies that filter immediately. The optional inclusive UTC start and end dates in **Time trends** also apply across the report.
5. **Reports & exports** saves the report definition, project, offline HTML and calculated CSVs. A saved definition recalculates against the active data. A project also restores the dataset and the per-page settings. Importing a different dataset starts a fresh report.

## Implemented coverage

| Area | Actual behavior |
|---|---|
| Mode and navigation | Nine business pages with separate controls, actions and results. Shared dataset, preparation, charts and workflow tools are also accessible. |
| Data connection and preparation | Shared CSV options/dense ARFF/project import; existing column profiles, missing/outlier evidence, preview/apply/undo/redo and source protection. Independent table joins/concatenation are available through existing workflow nodes. Business reports analyze the active workspace table, not an implicit relational model. |
| Measures/KPIs | Count, sum, mean, median, min, max, distinct; filtered record count, observed/finite measurement rows, missing/infinite counts, selected customer/entity count, explicitly mapped paired revenue/cost/profit/margin. No executable expression evaluation. |
| Filters | Up to eight AND conditions: equality/inequality, literal case-insensitive contains, numeric >/>=/</<=, missing/present, plus optional inclusive UTC calendar date bounds. Null group drill-down uses missing semantics; a literal `(missing)` group remains distinct. |
| Segmentation/Pareto | Descending actual segment values; configurable top 1–30, record counts, shares and cumulative percentages. Bar click cross-filters the report. Negative bars use a centered zero baseline. Pareto is defined only for nonnegative additive totals/counts; all groups contribute to its denominator even if only top N is shown. |
| Time intelligence | Day/week/month/quarter/year UTC buckets, actual aggregated values and record counts, missing/unparseable date count, latest versus previous **observed** period change. Calendar gaps retain their spacing and are not treated as zero; partial periods are explicitly disclosed. |
| Pivot | Two explicit dimensions and selected aggregation; preserves missing groups, distinguishes undefined numeric cells from absent count cells. Up to 100 row groups / 30 heading groups; distinct counts are not advertised as additive totals. |
| Targets/scenario | Target value, gap, attainment for positive targets, arithmetic -100% to +1000% sensitivity to selected metric. Zero denominators and all-missing measures stay undefined. A scenario is not a forecast, calibrated confidence interval, causal intervention or promised business outcome. |
| Drill-down | Up to 200 filtered source records and 30 columns in preview, with active row positions. Full filtered CSV preserves every selected row and all columns within the business input bounds. |
| Sharing/replay | Offline escaped HTML with settings/KPI/evidence tables; KPI, segment, trend, change-driver, pivot and full filtered-data CSV. Atomic destination writes and existing protected-path rules. Definition JSON and ordinary project configuration roundtrip. No data is uploaded. |
| Quality and UX | Real missing/exact-duplicate/infinity counts, explicit preparation link, light/dark and responsive layouts, local background calculation. Field names/category values are escaped in UI and HTML export. |

## Calculation contract and limits

- Up to **100,000 records / 300 columns** per business report. Maximum 500 segment groups, 1,000 observed time buckets, eight AND conditions, top 30 displayed groups and bounded previews. These are local processing safeguards, not a streaming or enterprise-size claim.
- Numeric aggregations exclude missing/infinite measurements. All-missing results remain undefined. Analytical floating-point aggregation avoids integer sum wraparound, but is **not decimal-exact bookkeeping**. Exported underlying data is separate from formatted KPI values.
- Profit/margin use only rows where both explicitly mapped revenue and cost are finite. Margin uses paired revenue as denominator; zero paired revenue returns undefined. Refunds/negative amounts are retained, not silently deleted.
- Distinct customer counts exclude missing labels. Count always counts matching records, including those with missing measurements. Filtering never cleans, imputes or versions the underlying dataset.
- With zero matching records, Count and Distinct are zero. Numeric aggregates and finance ratios are unavailable. The filtered CSV contains its column headers.
- Dates must be explicit text/datetime values; ambiguous numeric timestamps are rejected. Invalid/missing dates are excluded from trends and counted. Numeric KPIs without date-range filtering still include those rows. Trend comparisons use observed buckets and may compare partial periods.
- All report results are tied to the immutable active dataset revision. After cleaning, undo/replacement edits or reopening a project, build a fresh report before exporting. Switching display mode alone does not invalidate data or alter ML state.
- HTML/CSV exports contain private source values and are saved only to the chosen local destination. CSV content is raw data, not a formula execution environment; handle it appropriately when opening untrusted source values in spreadsheet software.

## Research and deliberate remaining differences

Official documentation informed the workflow rather than establishing universal tool parity:

- [Microsoft Power BI overview](https://learn.microsoft.com/en-us/power-bi/fundamentals/power-bi-overview) describes data connection, visual reporting, sharing, goals and governance across desktop/cloud components.
- [Power BI measures](https://learn.microsoft.com/en-us/power-bi/transform-model/desktop-measures) explains dynamic aggregations and report/model measures. This implementation supplies an explicit bounded aggregation selector; it does not implement DAX's expression language or relational evaluation semantics.
- [Tableau filter actions](https://help.tableau.com/current/pro/desktop/en-us/actions_filter.htm) informs shared filter context and mark-to-detail exploration. This mode implements segment-click filtering within the active table, not arbitrary cross-source sheet actions.
- [Tableau forecasting](https://help.tableau.com/current/pro/desktop/en-us/forecasting.htm) distinguishes actual forecasting models and constraints. ML Studio's business time trends and what-if values are explicitly descriptive/arithmetic; no unimplemented forecast model is shown as a prediction.

“A to Z” enterprise BI is not claimed complete. Remaining capabilities include SQL/Excel/warehouse/live connectors, semantic multi-table models and arbitrary DAX measures, free-layout dashboard authoring, scheduled refresh, cloud collaboration/publication, roles/row-level security/audit governance, geography/maps, validated seasonal forecasting and uncertainty, cohort/RFM/funnel/retention-specific models, and dashboard PDF/PPT/image composition. The existing ML engine/charts are accessible for additional analysis, but that does not make these business-specific workflows implemented. Future increments should add measured workflows with tests rather than placeholder menu entries.

## Verification

Business tests cover KPI arithmetic, period attribution, filter scope and empty results, independent groupings, exact source positions and identifiers, project reopening, legacy settings and export consistency. The native desktop verifier exercises all nine pages, seven aggregations, five calendar intervals, nine filter operators and seven exports. It also checks project reopening, mode switching and source preservation across three window widths and the light, dark and high-contrast themes. Run `python packaging/verify_business.py <temporary-output-directory>` to reproduce it.

## Change Drivers — 30 October extension

Business mode now includes a separate **Change drivers** navigation destination. Select Sum or Count in Report setup. On Change drivers, choose a grouping field, date and comparison interval, then select Compare periods. It aligns each segment across the latest two observed calendar buckets and shows previous/current values and signed contributions. Net change includes all groups; the table/CSV is bounded to 30 groups sorted by absolute change. No-observation groups contribute zero; a present group with no finite measurements stays undefined and prevents a misleading complete attribution total. Measure coverage is the percentage of matching records with observed/finite measures.

Driver CSV column names carry their period labels; offline HTML includes period identities, net-change context and the interpretation note. Contributions describe arithmetic changes, not causes or forecasts. Periods may be nonadjacent or partial. Existing filters, definitions, projects, exports and the ML workspace remain available. The source launcher loads these updates; older frozen bundles require a separate rebuild.
