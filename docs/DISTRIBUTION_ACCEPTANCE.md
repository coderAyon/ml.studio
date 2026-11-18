# Distribution acceptance — release candidate, 29 October 2026

This increment addresses delivery reliability. It does not declare the workbench market-ready or claim a clean Windows machine was tested.

## Reproduced gap and repair

The previous startup helper command executed `launch_splash.py` through `sys.executable`. That works with source Python but a frozen `MLStudio.exe` cannot interpret a loose Python script. Windowed frozen Python also lacks usable `sys.stdin`, making the old helper pipe insufficient.

Source and frozen startup now dispatch a dedicated `--launch-splash --splash-channel <private name>` helper before importing the ML engine. The helper uses a user-scoped Qt local socket. Commands queue while the main process imports the engine; when the parent exits, the socket disconnect closes the helper. Existing source animation diagnostics retain their pipe mode. The same project-root launcher remains in place.

Six regression tests first failed, then passed. Normal source startup acceptance verifies the first usable UI, real independently rendered animation, splash closure before reveal and repeated launch focusing the same process. A run concurrent with the initial cold build exceeded the old verifier's 45-second timeout; it later became ready at 57.39 seconds. A subsequent isolated run became ready at 6.75 seconds. These are observed timings on the development PC, not a general startup guarantee.

## Rebuild without replacing the project launcher

```powershell
.venv\Scripts\python.exe packaging/build_release.py --output dist\my-new-candidate
```

The output directory must be empty/new. The script builds a full onedir runtime, writes source/build provenance and package file hashes, and creates `START_HERE.txt`. It does not certify acceptance or produce a signed installer. Keep `MLStudio.exe` together with the complete `_internal` folder. The project-root EXE still requires its source and `.venv`.

For an existing manually built candidate, `build_release.finalize(package, output)` records the same manifest and hashes. Source hashes identify the checkout at finalization; if files are edited during a build, rebuild before using those hashes as artifact provenance.

## Runtime acceptance

Use a new evidence directory on each run:

```powershell
.venv\Scripts\python.exe packaging/verify_distribution.py `
  --executable "C:\Candidate\MLStudio-Research\MLStudio.exe" `
  --output "C:\CandidateQA\first-run" --frozen
```

The verifier removes Python, virtual-environment and Qt plugin overrides from the launched environment, starts from a separate working directory, verifies bundled module paths, requires actual splash animation, checks repeated launch activation, and stops only its own isolated processes. Removing Python from PATH on a developer PC is useful evidence, **not equivalent to removing Python from Windows**. Network adapters are not disabled by the verifier.

Run real computation acceptance as well, for example `MLStudio.exe --student-upgrade-smoke <new output folder>` and `--flow-smoke`. Source-only WebEngine tests do not prove packaged assets or scientific libraries were bundled correctly.

The relocated candidate passes six model/prediction checks and eleven current reactive-workflow checks with Python removed from PATH. These exercise training/test, held-out explanation, model save/open, schema mapping, prediction CSV/single records, charts, native port/node dragging, explicit imputation, prepared output, model activation and project save. The older `--audit-fix-smoke` command reaches eight checks but then fails on an obsolete `.library-node[data-kind=Dataset]` selector; it is **not counted as passing** and needs migration. The current workflow check uses the actual 42-step canvas and passes. No product failure is inferred solely from that obsolete selector.

Observed relocated startup: **42.39s** on the first cold run concurrent with other disk-intensive validation, and **5.70s** on a later warm run. Both close the splash before revealing the IDE and focus the same process on a second launch. These two observations are not a startup benchmark or a guarantee on customer hardware.

## Offline dependency acceptance

The complete Windows/Python 3.14 lock resolves to 39 binary wheels. A retained wheelhouse can provision a new virtual environment without package-index access:

```powershell
.venv\Scripts\python.exe -m pip download --only-binary=:all: `
  --dest build\offline-wheelhouse-py314 -r requirements\lock-windows-py314.txt
.venv\Scripts\python.exe -m venv build\offline-acceptance-venv
build\offline-acceptance-venv\Scripts\python.exe -m pip install --no-index `
  --only-binary=:all: --find-links build\offline-wheelhouse-py314 `
  -r requirements\lock-windows-py314.txt
```

The wheel manifest records actual filenames, sizes, SHA-256 and lock hash. Actual `--no-index` installation into a new virtual environment succeeds; all 39 installed versions match the lock, `pip check` passes, and that environment runs **459 tests with 14 existing warnings in 128.27s**. The original environment separately passes 459 tests in 78.68s. Wheels, temporary environments and distributions stay in ignored `build/` or `dist/`; do not commit them to the source repository. Offline pip installation validates dependency provisioning separately from the app's offline runtime.

**17 November 2026 refresh:** Code Lab added pinned `seaborn==0.13.2` and `statsmodels==0.15.0`; their transitive requirements are locked too, for **46 total wheel pins**. The retained wheelhouse was updated and installed with `--no-index` into a new Python 3.14 environment. `pip check` reports no broken requirements, and the focused Code Lab, command and embedded-UI suites pass **44 tests in 56.83s** there. The current development environment passes the complete suite (**550 passed, 14 warnings in 181.60s**). The portable PyInstaller candidate was not rebuilt or run for this update; `packaging/mlstudio.spec` now collects the dynamic notebook imports for a future candidate. The project-root launcher reads current source and its updated `.venv`.

The candidate folder contains 4,638 files, approximately 780.2 MB. A shareable onedir ZIP is under `dist/release-candidate-2026-10-29/MLStudio-0.4.0-candidate-win64.zip` (314,012,517 bytes). Every ZIP member passes CRC verification. Extract it completely before opening `MLStudio-Research/MLStudio.exe`; no separate Python is required by this bundle. SHA-256 and build/source provenance are recorded locally. This is an unsigned portable candidate, not an installed or publicly released product.

## Remaining public-launch gates

- Compile and actually test the per-user installer, upgrade and uninstall while preserving user projects/settings.
- Install and run the current candidate in a clean supported Windows VM with no Python or checkout and networking disconnected.
- Establish release signing/update/rollback and retained build provenance.
- Complete cancellation/crash recovery and measured memory/runtime acceptance from `RELEASE_READINESS.md`.

Machine-readable acceptance results are recorded under `examples/distribution-verified-2026-10-29/` as checks complete. A build or a resolved dependency graph alone must not be reported as installation success.
