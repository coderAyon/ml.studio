from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from mlstudio.code_lab import NotebookKernel
from mlstudio.code_project import (
    create_project_workspace,
    export_project_bundle,
    open_local_project_notebook,
    open_project_bundle,
    save_local_project_notebook,
    validate_project_goal,
)


def classification_frame():
    rows = 90
    age = np.arange(rows, dtype=float) % 30 + 18
    age[[4, 22, 56]] = np.nan
    city = np.array(["North", "South", "West"] * 30, dtype=object)
    city[[7, 19]] = None
    outcome = np.where(np.arange(rows) % 2, "Yes", "No")
    return pd.DataFrame({"age": age, "city": city, "target": outcome})


def run_notebook(project, cells):
    kernel = NotebookKernel(working_directory=project["directory"])
    outputs = []
    try:
        for cell in cells:
            if cell["type"] != "code":
                continue
            result = kernel.execute(cell["source"])
            assert result["ok"], f"Notebook cell failed:\n{cell['source']}\n{result['outputs']}"
            outputs.extend(result["outputs"])
    finally:
        kernel.close()
    return outputs


@pytest.mark.parametrize("task", ["classification", "regression", "clustering"])
def test_guided_project_notebook_runs_real_end_to_end(task, tmp_path):
    if task == "classification":
        frame, target = classification_frame(), "target"
    elif task == "regression":
        frame = classification_frame()
        frame["target"] = frame["age"].fillna(frame["age"].median()) * 2.2 + np.arange(len(frame)) % 7
        target = "target"
    else:
        frame = classification_frame().drop(columns="target")
        frame["second measurement"] = frame["age"].fillna(25) * 0.7
        target = None

    project = create_project_workspace(tmp_path / "projects", frame, f"student {task}", task, target, "source.csv")
    try:
        assert (tmp_path / "projects" / Path(project["directory"]).name / "data" / "dataset.csv").is_file()
        assert project["rows"] == len(frame)
        outputs = run_notebook(project, project["cells"])
        if task == "clustering":
            results = pd.read_csv(Path(project["directory"]) / "results" / "clustered_data.csv")
            assert "cluster" in results
            assert any("Silhouette score" in item.get("text", "") for item in outputs)
        else:
            predictions = pd.read_csv(Path(project["directory"]) / "results" / "test_predictions.csv")
            assert len(predictions) > 0
            assert {"actual", "predicted"} <= set(predictions)
            assert (Path(project["directory"]) / "models" / "trained_pipeline.skops").is_file()
            comparison = next(item for item in outputs if item["kind"] == "table" and "Model" in item["columns"])
            assert comparison["rows_total"] == 3
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_project_bundle_reopens_dataset_and_notebook_without_running_cells(tmp_path):
    frame = classification_frame()
    project = create_project_workspace(tmp_path / "projects", frame, "portable example", "classification", "target", "input.csv")
    try:
        run_notebook(project, project["cells"])
        bundle = export_project_bundle(tmp_path / "portable.mlproject.zip", project, project["cells"])
        with zipfile.ZipFile(bundle) as archive:
            assert "results/test_predictions.csv" in archive.namelist()
            assert "models/trained_pipeline.skops" in archive.namelist()
        reopened = open_project_bundle(bundle, tmp_path / "reopened")
        try:
            assert reopened["name"] == "portable example"
            assert reopened["task"] == "classification"
            assert reopened["target"] == "target"
            assert reopened["cells"][0]["outputs"] == []
            assert {artifact["name"] for artifact in reopened["artifacts"]} == {
                "results/test_predictions.csv", "models/trained_pipeline.skops"
            }
            restored = pd.read_csv(Path(reopened["directory"]) / "data" / "dataset.csv")
            pd.testing.assert_frame_equal(restored, frame)
            outputs = run_notebook(reopened, reopened["cells"])
            assert any("Final test macro F1" in item.get("text", "") for item in outputs)
        finally:
            import shutil

            shutil.rmtree(reopened["directory"], ignore_errors=True)
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_local_project_reopens_from_notebook_without_running_saved_cells(tmp_path):
    project = create_project_workspace(tmp_path / "projects", classification_frame(), "local project", "classification", "target", "input.csv")
    try:
        project["cells"][1]["source"] += "\nlocal_project_check = True"
        save_local_project_notebook(project, project["cells"])
        notebook = Path(project["directory"]) / "notebook.ipynb"
        reopened = open_local_project_notebook(notebook, project["cells"])

        assert reopened["name"] == "local project"
        assert reopened["directory"] == project["directory"]
        assert reopened["cells"][1]["outputs"] == []
        assert "local_project_check" in reopened["cells"][1]["source"]
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_project_import_rejects_unexpected_archive_paths(tmp_path):
    project = create_project_workspace(tmp_path / "projects", classification_frame(), "safe", "classification", "target", "input.csv")
    try:
        bundle = export_project_bundle(tmp_path / "safe.mlproject.zip", project, project["cells"])
        malicious = tmp_path / "unexpected.mlproject.zip"
        with zipfile.ZipFile(bundle, "r") as source, zipfile.ZipFile(malicious, "w") as destination:
            for item in source.infolist():
                destination.writestr(item.filename, source.read(item.filename))
            destination.writestr("../outside.txt", "must not extract")
        with pytest.raises(ValueError, match="supported ML Studio"):
            open_project_bundle(malicious, tmp_path / "restored")
        assert not (tmp_path / "outside.txt").exists()
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_project_import_checks_manifest_dimensions_against_data(tmp_path):
    project = create_project_workspace(tmp_path / "projects", classification_frame(), "dimensions", "classification", "target", "input.csv")
    try:
        bundle = export_project_bundle(tmp_path / "dimensions.mlproject.zip", project, project["cells"])
        changed = tmp_path / "wrong-dimensions.mlproject.zip"
        with zipfile.ZipFile(bundle, "r") as source:
            entries = {name: source.read(name) for name in source.namelist()}
        manifest = json.loads(entries["manifest.json"])
        manifest["rows"] += 1
        entries["manifest.json"] = json.dumps(manifest).encode("utf-8")
        with zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_DEFLATED) as output:
            for name, payload in entries.items():
                output.writestr(name, payload)
        with pytest.raises(ValueError, match="row count does not match"):
            open_project_bundle(changed, tmp_path / "restored")
        assert not list((tmp_path / "restored").glob("*"))
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_project_round_trip_preserves_long_text_fields(tmp_path):
    long_text = "project description " * 12_000
    frame = pd.DataFrame({"description": [long_text, "short", "medium"], "target": ["a", "b", "a"]})
    project = create_project_workspace(tmp_path / "projects", frame, "long text", "classification", "target", "text.csv")
    try:
        bundle = export_project_bundle(tmp_path / "long-text.mlproject.zip", project, project["cells"])
        reopened = open_project_bundle(bundle, tmp_path / "reopened")
        try:
            restored = pd.read_csv(Path(reopened["directory"]) / "data" / "dataset.csv")
            assert restored.loc[0, "description"] == long_text
        finally:
            import shutil

            shutil.rmtree(reopened["directory"], ignore_errors=True)
    finally:
        import shutil

        shutil.rmtree(project["directory"], ignore_errors=True)


def test_project_goal_validation_fails_with_actionable_reasons():
    with pytest.raises(ValueError, match="at least one numeric"):
        validate_project_goal(pd.DataFrame({"label": ["a", "b"]}), "clustering", None)
    with pytest.raises(ValueError, match="two observed values"):
        validate_project_goal(pd.DataFrame({"x": [1, 2], "target": ["same", None]}), "classification", "target")
