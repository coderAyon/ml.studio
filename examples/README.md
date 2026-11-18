# Verification records

This folder retains compact historical acceptance results, audit reproductions,
current large-data measurements (including failed UI checks), and selected recent
interface screenshots. Results describe the source and environment at the time of
each run; older successful checks do not override newer failures.

On 30 October 2026, generated synthetic CSVs, exported reports/projects/models,
test databases/preferences, duplicate historical screenshots, logs and an old
exported copy of the application source were removed. Older documents and result
records may mention those generated artifacts; they are no longer distributed
with the source. Test results were retained without changing their verdicts.

Keep reusable test code in `tests/`, the existing UI acceptance modules in
`src/mlstudio/`, and distribution/benchmark tools in `packaging/`. These scripts
generate their own fixtures; they do not require the removed example outputs.
For new local runs, use an ignored output directory such as
`build/acceptance/<run-name>`. Promote only useful, reviewed result evidence here.

The latest scale findings and reproduction commands are documented in
[large-data acceptance](../docs/LARGE_DATA_ACCEPTANCE_2026_10_29.md). The
[distribution record](../docs/DISTRIBUTION_ACCEPTANCE.md) distinguishes the source
launcher from the separate bundled candidate.
