"""Portable, review-before-run Code Lab ML project notebooks."""
from __future__ import annotations

import hashlib
import csv
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .code_lab import decode_ipynb, encode_ipynb, new_cell, write_ipynb

PROJECT_FORMAT = "mlstudio-code-project"
PROJECT_VERSION = 1
LOCAL_PROJECT_FORMAT = "mlstudio-local-code-project"
LOCAL_PROJECT_VERSION = 1
MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024
MAX_PROJECT_DATA_BYTES = 1_000_000_000
MAX_PROJECT_BYTES = MAX_PROJECT_DATA_BYTES + 16 * 1024 * 1024
PROJECT_FILES = {"notebook.ipynb", "README.md", "requirements.txt", "data/dataset.csv"}
PROJECT_ARTIFACTS = {"results/test_predictions.csv", "results/clustered_data.csv", "models/trained_pipeline.skops"}
REQUIREMENT_DISTRIBUTIONS = ("numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "statsmodels", "skops")


def _project_slug(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise ValueError("Enter a project name between 1 and 80 characters.")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-_")
    if not slug:
        raise ValueError("Use at least one letter or number in the project name.")
    return slug[:60]


def validate_project_goal(frame: pd.DataFrame, task: str, target: str | None) -> str | None:
    if task not in {"classification", "regression", "clustering"}:
        raise ValueError("Choose classification, regression, or clustering.")
    if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame.columns) < 1:
        raise ValueError("Load a dataset with at least one row and one column first.")
    if not frame.columns.is_unique:
        raise ValueError("Resolve duplicate column names before creating a project.")
    if task == "clustering":
        numeric = frame.select_dtypes(include="number").columns
        if not len(numeric):
            raise ValueError("Clustering needs at least one numeric column. Convert a column first.")
        return None
    if not isinstance(target, str) or target not in frame.columns:
        raise ValueError("Choose an outcome column that exists in the active dataset.")
    if len(frame.columns) < 2:
        raise ValueError("Keep at least one input column besides the outcome column.")
    if frame[target].nunique(dropna=True) < 2:
        raise ValueError("The selected outcome needs at least two observed values for training.")
    if task == "regression":
        numeric = pd.to_numeric(frame[target], errors="coerce")
        if numeric.notna().sum() < 2:
            raise ValueError("Regression needs at least two numeric outcome values. Choose another column or Classification.")
    return target


def _cell(cell_type: str, source: str):
    return new_cell(cell_type, source)


def project_template(name: str, task: str, target: str | None, dataset_name: str) -> list[dict]:
    """Build an executable, dataset-relative notebook; it is never run on import."""
    _project_slug(name)
    if task not in {"classification", "regression", "clustering"}:
        raise ValueError("Choose classification, regression, or clustering.")
    if task != "clustering" and (not isinstance(target, str) or not target.strip()):
        raise ValueError("Choose an outcome column for the supervised project.")
    title = name.strip()
    data_cell = '''from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("data") / "dataset.csv"
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} rows × {len(df.columns)} columns from {DATA_PATH}")
df.head()'''
    explore_cell = '''print("Dataset shape:", df.shape)
print("Duplicate rows:", int(df.duplicated().sum()))
print("Missing values by column:")
print(df.isna().sum().sort_values(ascending=False).to_string())
df.describe(include="all").T'''
    numeric_plot = '''numeric_columns = df.select_dtypes(include="number").columns.tolist()
if numeric_columns:
    column = numeric_columns[0]
    df[column].dropna().plot(kind="hist", bins=20, color="#7051d5", edgecolor="white")
    plt.title(f"Distribution · {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.show()
else:
    print("No numeric columns are available for a histogram.")'''
    cells = [
        _cell("markdown", f"# {title}\n\n**Goal:** {task.title()}\n\nThis project contains a local dataset snapshot and a reusable notebook. Inspect each cell, then run it yourself. The original ML Studio source file is not changed."),
        _cell("code", data_cell),
        _cell("markdown", "## 1. Understand the data\n\nCheck the row/column count, missing values, duplicates, and value ranges before choosing transformations."),
        _cell("code", explore_cell),
        _cell("markdown", "## 2. Look at a distribution\n\nThis plot is an exploratory view. It does not change the data."),
        _cell("code", numeric_plot),
    ]
    if task == "clustering":
        clustering = '''from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

feature_columns = df.select_dtypes(include="number").columns.tolist()
X_numeric = df[feature_columns].replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
if len(X_numeric) < 3 or X_numeric.shape[1] < 1:
    raise ValueError("Clustering needs at least 3 rows and one usable numeric feature.")
X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_numeric))
n_clusters = min(3, len(X_scaled) - 1)
cluster_model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
cluster_labels = cluster_model.fit_predict(X_scaled)
clustered_data = df.copy()
clustered_data["cluster"] = cluster_labels
cluster_sizes = clustered_data["cluster"].value_counts().sort_index().rename("rows").to_frame()
if 1 < len(set(cluster_labels)) < len(cluster_labels):
    silhouette = silhouette_score(X_scaled, cluster_labels)
    print(f"Silhouette score: {silhouette:.3f} (higher can mean better-separated groups)")
else:
    print("Silhouette score is undefined because the model found fewer than 2 usable groups.")
cluster_sizes'''
        cluster_plot = '''from sklearn.decomposition import PCA

coordinates = PCA(n_components=min(2, X_scaled.shape[1]), random_state=42).fit_transform(X_scaled)
if coordinates.shape[1] == 1:
    coordinates = np.column_stack([coordinates[:, 0], np.zeros(len(coordinates))])
plt.scatter(coordinates[:, 0], coordinates[:, 1], c=cluster_labels, cmap="viridis", alpha=0.8)
plt.title("K-Means groups · PCA view")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.tight_layout()
plt.show()
clustered_data.head()'''
        save_cluster = '''from pathlib import Path

Path("results").mkdir(exist_ok=True)
clustered_data.to_csv(Path("results") / "clustered_data.csv", index=False)
print("Saved results/clustered_data.csv")'''
        cells.extend([
            _cell("markdown", "## 3. Find and inspect groups\n\nThis is unsupervised exploration: there is no outcome column. Numeric features are imputed and scaled before K-Means. Review different cluster counts and the original feature distributions before treating groups as meaningful."),
            _cell("code", clustering),
            _cell("markdown", "## 4. Visualize and export\n\nPCA projects the scaled inputs into a two-dimensional view. It is only a visualization of the groups, not proof that the groups are correct."),
            _cell("code", cluster_plot),
            _cell("code", save_cluster),
        ])
        return cells

    target_literal = json.dumps(target, ensure_ascii=False)
    is_classification = task == "classification"
    splitter = '''from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

TARGET = ''' + target_literal + '''
TASK = "''' + task + '''"
model_frame = df.dropna(subset=[TARGET]).copy()
X = model_frame.drop(columns=[TARGET])
y = model_frame[TARGET]
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")
if X.empty:
    raise ValueError("No input features remain after selecting the outcome.")
if y.nunique() < 2:
    raise ValueError("The outcome needs at least two observed values.")

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = [column for column in X.columns if column not in numeric_features]
numeric_pipeline = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical_pipeline = Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("category", categorical_pipeline, categorical_features),
])

if TASK == "classification":
    class_counts = y.value_counts()
    test_rows = int(np.ceil(len(y) * 0.25))
    if class_counts.min() < 2 or class_counts.size > test_rows:
        raise ValueError("Some outcome classes are too rare for a stratified holdout. Review the target or use more examples per class.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    fold_count = min(5, int(y_train.value_counts().min()))
    if fold_count < 2:
        raise ValueError("Each class needs at least two training examples for cross-validation.")
    cv = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=42)
    scoring = "f1_macro"
    candidates = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1, class_weight="balanced"),
    }
else:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    fold_count = min(5, len(X_train))
    if fold_count < 2:
        raise ValueError("Add more rows to compare regression models with cross-validation.")
    cv = KFold(n_splits=fold_count, shuffle=True, random_state=42)
    scoring = "neg_mean_absolute_error"
    candidates = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
    }

print(f"Train rows: {len(X_train):,} · final test rows: {len(X_test):,}")
print("Preprocessing is fitted inside each training fold; the final test rows stay untouched during comparison.")
X_train.head()'''
    compare = '''comparison_rows = []
pipelines = {}
for model_name, estimator in candidates.items():
    candidate = Pipeline([("prepare", preprocessor), ("model", estimator)])
    scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    pipelines[model_name] = candidate
    comparison_rows.append({"Model": model_name, "CV mean": float(scores.mean()), "CV std": float(scores.std()), "Folds": fold_count})
comparison = pd.DataFrame(comparison_rows).sort_values("CV mean", ascending=False).reset_index(drop=True)
print("Classification uses macro F1 (higher is better). Regression uses negative MAE (closer to zero is better).")
comparison'''
    if is_classification:
        evaluate = '''from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

selected_name = comparison.iloc[0]["Model"]
best_pipeline = pipelines[selected_name]
best_pipeline.fit(X_train, y_train)
test_predictions = best_pipeline.predict(X_test)
print(f"Selected using training-fold CV only: {selected_name}")
print(f"Final test accuracy: {accuracy_score(y_test, test_predictions):.3f}")
print(f"Final test macro F1: {f1_score(y_test, test_predictions, average='macro', zero_division=0):.3f}")
print()
print("Per-class test report:")
print(classification_report(y_test, test_predictions, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, test_predictions, xticks_rotation="vertical", cmap="Purples")
plt.tight_layout()
plt.show()'''
    else:
        evaluate = '''from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

selected_name = comparison.iloc[0]["Model"]
best_pipeline = pipelines[selected_name]
best_pipeline.fit(X_train, y_train)
test_predictions = best_pipeline.predict(X_test)
test_mae = mean_absolute_error(y_test, test_predictions)
test_rmse = float(np.sqrt(mean_squared_error(y_test, test_predictions)))
test_r2 = r2_score(y_test, test_predictions) if len(y_test) > 1 else None
print(f"Selected using training-fold CV only: {selected_name}")
pd.DataFrame([{"Final test MAE": test_mae, "Final test RMSE": test_rmse, "Final test R²": test_r2}])'''
    prediction_export = '''from pathlib import Path

Path("results").mkdir(exist_ok=True)
test_results = pd.DataFrame({
    "source_row": X_test.index,
    "actual": y_test.to_numpy(),
    "predicted": test_predictions,
})
test_results.to_csv(Path("results") / "test_predictions.csv", index=False)
print("Saved held-out predictions to results/test_predictions.csv")
test_results.head()'''
    save_model = '''from pathlib import Path
import skops.io as sio

Path("models").mkdir(exist_ok=True)
model_path = Path("models") / "trained_pipeline.skops"
sio.dump(best_pipeline, model_path)
print(f"Saved the fitted preprocessing + model pipeline to {model_path}")
print("Before loading a model file, inspect its untrusted types and only trust types from a project you control.")
print("Untrusted types to review:", sio.get_untrusted_types(file=model_path))'''
    cells.extend([
        _cell("markdown", f"## 3. Set up a fair {task} experiment\n\nOutcome column: `{target}`. Rows with a missing outcome are excluded because the answer is unknown. Missing feature values, scaling, and category encoding are fitted within training folds to prevent leakage. The final holdout is reserved for one last evaluation."),
        _cell("code", splitter),
        _cell("markdown", "## 4. Compare real baselines and models\n\nModels are compared with cross-validation on training rows only. No method is selected using the final test set."),
        _cell("code", compare),
        _cell("markdown", "## 5. Evaluate once on the held-out rows\n\nThe selected method is chosen by training-fold CV, then scored on the untouched test rows. Treat this as an exploratory estimate; repeated project changes can still overfit the holdout."),
        _cell("code", evaluate),
        _cell("markdown", "## 6. Export results and the fitted pipeline\n\nPredictions are saved as CSV. The model uses skops serialization. Review the reported types before loading any saved model; never load model files from an untrusted source."),
        _cell("code", prediction_export),
        _cell("code", save_model),
    ])
    return cells


def create_project_workspace(root, frame: pd.DataFrame, name: str, task: str, target: str | None,
                             dataset_name: str) -> dict:
    """Create a local project workspace and copy the active data snapshot."""
    target = validate_project_goal(frame, task, target)
    slug = _project_slug(name)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    project_dir = root / f"{slug}-{uuid4().hex[:8]}"
    data_dir = project_dir / "data"
    data_dir.mkdir(parents=True)
    temporary_data = data_dir / "dataset.csv.tmp"
    try:
        frame.to_csv(temporary_data, index=False, encoding="utf-8")
        os.replace(temporary_data, data_dir / "dataset.csv")
        cells = project_template(name.strip(), task, target, dataset_name)
        write_ipynb(project_dir / "notebook.ipynb", cells)
        project = {
            "name": name.strip(), "task": task, "target": target,
            "dataset_name": str(dataset_name), "rows": int(len(frame)),
            "columns": int(len(frame.columns)), "directory": str(project_dir),
            "cells": cells,
        }
        (project_dir / "README.md").write_text(_project_readme(project), encoding="utf-8")
        (project_dir / "requirements.txt").write_text(_read_requirements(), encoding="utf-8")
        _write_local_manifest(project)
    except BaseException:
        shutil.rmtree(project_dir, ignore_errors=True)
        raise
    return project


def _read_requirements() -> str:
    from importlib.metadata import PackageNotFoundError, version

    lines = ["# Runtime versions used by this ML Studio project"]
    for distribution in REQUIREMENT_DISTRIBUTIONS:
        try:
            lines.append(f"{distribution}=={version(distribution)}")
        except PackageNotFoundError:
            continue
    lines.append("# Install JupyterLab separately if you want to run this notebook outside ML Studio.")
    lines.append("# This file records versions; it does not install packages automatically.")
    return "\n".join(lines) + "\n"


def _project_readme(project: dict) -> str:
    target = f" - outcome: {project['target']}" if project.get("target") else ""
    return (
        f"# {project['name']}\n\n"
        f"Goal: {project['task']}{target}\n\n"
        f"Dataset snapshot: `data/dataset.csv` ({project['rows']:,} rows x {project['columns']} columns).\n\n"
        "Open `notebook.ipynb` in ML Studio Code Lab or JupyterLab. The notebook is not run automatically. "
        "In JupyterLab, start it from this extracted project folder so the relative data path resolves.\n\n"
        "The supervised starter compares models with cross-validation on training rows, then evaluates the selected pipeline once on a held-out test set. "
        "Review preprocessing, target meaning, class balance, and results before drawing conclusions.\n\n"
        "When present, the project ZIP includes the generated test predictions or cluster labels and the fitted skops pipeline. "
        "Install the listed Python requirements in a separate trusted environment if needed. The project ZIP does not install packages. "
        "The `models/*.skops` file is produced only after running the model-save notebook cell; review untrusted types before loading it.\n\n"
        "The snapshot contains the active dataset version at project creation. ML Studio's original source CSV is left untouched.\n"
    )


def project_artifacts(project: dict | None) -> list[dict]:
    """List known outputs; arbitrary user files are not silently added to a ZIP."""
    if not project:
        return []
    root = Path(project["directory"]).resolve()
    artifacts = []
    for relative in sorted(PROJECT_ARTIFACTS):
        path = root / relative
        try:
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                continue
            artifacts.append({"name": relative, "bytes": path.stat().st_size})
        except OSError:
            continue
    return artifacts


def _write_local_manifest(project: dict):
    root = Path(project["directory"]).resolve()
    dataset = (root / "data" / "dataset.csv").resolve()
    if not dataset.is_file() or not dataset.is_relative_to(root):
        raise ValueError("The project dataset snapshot is missing.")
    payload = {
        "format": LOCAL_PROJECT_FORMAT, "version": LOCAL_PROJECT_VERSION,
        "name": project["name"], "task": project["task"], "target": project.get("target"),
        "dataset_name": project.get("dataset_name", "dataset.csv"),
        "rows": int(project["rows"]), "columns": int(project["columns"]),
        "dataset_sha256": _sha256_file(dataset),
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root,
                                         prefix=".mlstudio-project.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / ".mlstudio-project.json")
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_local_project_notebook(project: dict, cells: list[dict]):
    root = Path(project["directory"]).resolve()
    notebook = (root / "notebook.ipynb").resolve()
    if not notebook.is_relative_to(root):
        raise ValueError("The notebook path must stay inside the project directory.")
    write_ipynb(notebook, cells)


def open_local_project_notebook(notebook_path, cells: list[dict]) -> dict | None:
    notebook = Path(notebook_path).resolve()
    if notebook.name != "notebook.ipynb":
        return None
    root = notebook.parent
    metadata_path = root / ".mlstudio-project.json"
    if not metadata_path.is_file():
        return None
    if metadata_path.stat().st_size > 64 * 1024:
        raise ValueError("The local Code Lab project manifest is too large.")
    try:
        manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("The local Code Lab project manifest could not be read.") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != LOCAL_PROJECT_FORMAT
            or manifest.get("version") != LOCAL_PROJECT_VERSION):
        raise ValueError("This is not a supported local ML Studio Code Lab project.")
    slug = _project_slug(manifest.get("name"))
    task, target = manifest.get("task"), manifest.get("target")
    if task not in {"classification", "regression", "clustering"}:
        raise ValueError("The local project goal is invalid.")
    if task == "clustering" and target is not None:
        raise ValueError("The local clustering project has an unexpected outcome column.")
    if task != "clustering" and (not isinstance(target, str) or not target.strip()):
        raise ValueError("The local project is missing its outcome column.")
    dataset_name = manifest.get("dataset_name")
    if (not isinstance(dataset_name, str) or not dataset_name.strip()
            or any(separator in dataset_name for separator in ("/", "\\")) or len(dataset_name) > 255):
        raise ValueError("The local project dataset name is invalid.")
    dataset = (root / "data" / "dataset.csv").resolve()
    if not dataset.is_file() or not dataset.is_relative_to(root):
        raise ValueError("The local project dataset snapshot is missing.")
    expected = manifest.get("dataset_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("The local project dataset checksum is invalid.")
    if _sha256_file(dataset) != expected:
        raise ValueError("The local project dataset changed. Recreate the project snapshot before reopening it.")
    _validate_project_csv(dataset, {**manifest, "task": task, "target": target})
    return {
        "name": manifest["name"], "task": task, "target": target,
        "dataset_name": dataset_name, "rows": manifest["rows"],
        "columns": manifest["columns"], "directory": str(root),
        "cells": cells, "artifacts": project_artifacts({"directory": str(root)}),
    }


def _validate_project_csv(path: Path, manifest: dict):
    rows, columns = manifest.get("rows"), manifest.get("columns")
    if (isinstance(rows, bool) or not isinstance(rows, int) or rows < 1
            or isinstance(columns, bool) or not isinstance(columns, int) or columns < 1):
        raise ValueError("The project manifest has invalid dataset dimensions.")
    field_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(MAX_PROJECT_DATA_BYTES)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if len(header) != columns or len(set(header)) != columns:
                raise ValueError("Project dataset columns do not match the manifest or contain duplicate names.")
            if manifest["task"] != "clustering" and manifest["target"] not in header:
                raise ValueError("Project outcome column is missing from its dataset snapshot.")
            actual_rows = 0
            for row in reader:
                if len(row) != columns:
                    raise ValueError("A project dataset row has a different number of fields from its header.")
                actual_rows += 1
    except (OSError, UnicodeError, csv.Error, StopIteration) as exc:
        raise ValueError(f"Could not read the project dataset snapshot: {exc}") from exc
    finally:
        csv.field_size_limit(field_limit)
    if actual_rows != rows:
        raise ValueError("Project dataset row count does not match the manifest.")


def export_project_bundle(destination, project: dict, cells: list[dict]) -> Path:
    """Write a portable zip without changing the project snapshot or source CSV."""
    project_dir = Path(project["directory"]).resolve()
    data_path = (project_dir / "data" / "dataset.csv").resolve()
    if not data_path.is_file() or not data_path.is_relative_to(project_dir):
        raise ValueError("The project dataset snapshot is missing. Recreate the project from the active dataset.")
    notebook_bytes = json.dumps(encode_ipynb(cells), ensure_ascii=False, indent=1).encode("utf-8")
    if len(notebook_bytes) > MAX_NOTEBOOK_BYTES:
        raise ValueError("Notebook file is larger than 8 MB. Clear outputs and try again.")
    requirements = _read_requirements().encode("utf-8")
    readme = _project_readme(project).encode("utf-8")
    write_ipynb(project_dir / "notebook.ipynb", cells)
    (project_dir / "README.md").write_bytes(readme)
    (project_dir / "requirements.txt").write_bytes(requirements)
    entries = {
        "notebook.ipynb": None,
        "README.md": None,
        "requirements.txt": None,
        "data/dataset.csv": data_path,
    }
    for artifact in project_artifacts(project):
        entries[artifact["name"]] = (project_dir / artifact["name"]).resolve()
    if any(path is not None and (not path.is_file() or not path.is_relative_to(project_dir))
           for path in entries.values()):
        raise ValueError("A project output is missing or points outside the project folder.")
    if sum(path.stat().st_size for path in entries.values() if path is not None) + len(notebook_bytes) + len(readme) + len(requirements) > MAX_PROJECT_DATA_BYTES:
        raise ValueError("The project dataset and generated artifacts exceed the 1 GB project limit.")
    destination = Path(destination).resolve()
    if destination.suffix.lower() != ".zip":
        destination = destination.with_suffix(".zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=destination.parent, prefix=destination.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            hashes = {}
            for relative, source_path in entries.items():
                if relative == "notebook.ipynb":
                    archive.writestr(relative, notebook_bytes)
                    hashes[relative] = hashlib.sha256(notebook_bytes).hexdigest()
                elif relative == "README.md":
                    archive.writestr(relative, readme)
                    hashes[relative] = hashlib.sha256(readme).hexdigest()
                elif relative == "requirements.txt":
                    archive.writestr(relative, requirements)
                    hashes[relative] = hashlib.sha256(requirements).hexdigest()
                else:
                    with source_path.open("rb") as input_stream, archive.open(relative, "w") as output_stream:
                        digest = hashlib.sha256()
                        while True:
                            block = input_stream.read(1024 * 1024)
                            if not block:
                                break
                            output_stream.write(block)
                            digest.update(block)
                        hashes[relative] = digest.hexdigest()
            manifest = {
                "format": PROJECT_FORMAT, "version": PROJECT_VERSION,
                "name": project["name"], "task": project["task"], "target": project.get("target"),
                "dataset_name": project.get("dataset_name", "dataset.csv"),
                "rows": int(project["rows"]), "columns": int(project["columns"]),
                "files": hashes,
            }
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        if temporary.stat().st_size > MAX_PROJECT_BYTES:
            raise ValueError("Project bundle exceeds the 1 GB size limit.")
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination


def open_project_bundle(source, projects_root) -> dict:
    """Validate a project ZIP and copy only its fixed, expected files locally."""
    source = Path(source)
    if not source.is_file() or source.stat().st_size > MAX_PROJECT_BYTES:
        raise ValueError("Choose a project ZIP smaller than 1 GB.")
    projects_root = Path(projects_root).resolve()
    projects_root.mkdir(parents=True, exist_ok=True)
    temporary_dir = None
    try:
        with zipfile.ZipFile(source, "r") as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            allowed_names = PROJECT_FILES | PROJECT_ARTIFACTS | {"manifest.json"}
            if (len(names) != len(set(names)) or "manifest.json" not in names
                    or set(names) - allowed_names):
                raise ValueError("This ZIP is not a supported ML Studio Code Lab project bundle.")
            if any(item.flag_bits & 1 or (item.external_attr >> 16) & 0o170000 == 0o120000 for item in infos):
                raise ValueError("Encrypted files and symbolic links are not allowed in a project bundle.")
            sizes = {item.filename: item.file_size for item in infos}
            if sizes["manifest.json"] > 64 * 1024:
                raise ValueError("Project manifest exceeds its size limit.")
            try:
                manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("The project manifest is not valid UTF-8 JSON.") from exc
            if (not isinstance(manifest, dict) or manifest.get("format") != PROJECT_FORMAT
                    or manifest.get("version") != PROJECT_VERSION):
                raise ValueError("This ML Studio project version is not supported.")
            name = manifest.get("name")
            slug = _project_slug(name)
            task = manifest.get("task")
            target = manifest.get("target")
            if task not in {"classification", "regression", "clustering"}:
                raise ValueError("The project goal is invalid.")
            if task == "clustering" and target is not None:
                raise ValueError("The clustering project has an unexpected target column.")
            if task != "clustering" and (not isinstance(target, str) or not target.strip()):
                raise ValueError("The supervised project is missing its outcome column.")
            dataset_name = manifest.get("dataset_name")
            if (not isinstance(dataset_name, str) or not dataset_name.strip()
                    or any(separator in dataset_name for separator in ("/", "\\")) or len(dataset_name) > 255):
                raise ValueError("The project dataset name is invalid.")
            hashes = manifest.get("files")
            if (not isinstance(hashes, dict) or not PROJECT_FILES <= set(hashes)
                    or set(hashes) - (PROJECT_FILES | PROJECT_ARTIFACTS)
                    or set(names) != set(hashes) | {"manifest.json"}):
                raise ValueError("The project manifest does not match the supported project files.")
            if (sizes.get("notebook.ipynb", 0) > MAX_NOTEBOOK_BYTES
                    or sizes.get("README.md", 0) > 1_000_000
                    or sizes.get("requirements.txt", 0) > 64 * 1024
                    or sizes.get("data/dataset.csv", 0) > MAX_PROJECT_DATA_BYTES
                    or sum(sizes.values()) > MAX_PROJECT_BYTES):
                raise ValueError("Project contents exceed their size limit.")
            for key in hashes:
                if not isinstance(hashes[key], str) or not re.fullmatch(r"[0-9a-f]{64}", hashes[key]):
                    raise ValueError("The project manifest has an invalid file checksum.")
            notebook_bytes = archive.read("notebook.ipynb")
            if hashlib.sha256(notebook_bytes).hexdigest() != hashes["notebook.ipynb"]:
                raise ValueError("Notebook checksum does not match the project manifest.")
            # Decode without restoring saved output or executing any cell.
            cells = decode_ipynb(notebook_bytes)
            project_id = f"{slug}-{uuid4().hex[:8]}"
            final_dir = (projects_root / project_id).resolve()
            if not final_dir.is_relative_to(projects_root):
                raise ValueError("Invalid project destination.")
            temporary_dir = Path(tempfile.mkdtemp(prefix=".import-", dir=projects_root))
            for relative, expected_digest in hashes.items():
                destination = temporary_dir / relative
                if not destination.resolve().is_relative_to(temporary_dir.resolve()):
                    raise ValueError("The project contains an unsafe output path.")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(relative) as zipped_file, destination.open("wb") as copied_file:
                    actual_digest = _sha256_stream_copy(zipped_file, copied_file)
                if actual_digest != expected_digest:
                    raise ValueError(f"Project file checksum does not match: {relative}")
            _validate_project_csv(temporary_dir / "data" / "dataset.csv", manifest)
            _write_local_manifest({
                "name": name, "task": task, "target": target, "dataset_name": dataset_name,
                "rows": manifest["rows"], "columns": manifest["columns"],
                "directory": str(temporary_dir),
            })
            os.replace(temporary_dir, final_dir)
            temporary_dir = None
            return {
                "name": name, "task": task, "target": target,
                "dataset_name": dataset_name,
                "rows": manifest.get("rows"), "columns": manifest.get("columns"),
                "directory": str(final_dir), "cells": cells,
                "artifacts": project_artifacts({"directory": str(final_dir)}),
            }
    except zipfile.BadZipFile as exc:
        raise ValueError("This file is not a valid project ZIP.") from exc
    finally:
        if temporary_dir is not None:
            shutil.rmtree(temporary_dir, ignore_errors=True)


def _sha256_stream_copy(source, destination) -> str:
    digest = hashlib.sha256()
    while True:
        block = source.read(1024 * 1024)
        if not block:
            return digest.hexdigest()
        digest.update(block)
        destination.write(block)
