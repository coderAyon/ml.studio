import json
import io
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from mlstudio.app import MainWindow
from mlstudio.code_lab import (
    NotebookKernel,
    decode_ipynb,
    encode_ipynb,
    install_python_package,
    new_cell,
    validate_package_name,
)
from mlstudio.desktop import StudioBridge


def test_ipynb_round_trip_preserves_code_and_markdown_but_not_stale_outputs():
    cells = [
        new_cell("markdown", "# Notes\nA short explanation."),
        {
            "id": "cell-2",
            "type": "code",
            "source": "answer = 6 * 7\nanswer",
            "outputs": [{"kind": "text", "text": "42"}],
            "execution_count": 3,
        },
    ]
    serialized = encode_ipynb(cells)
    assert serialized["nbformat_minor"] == 5
    assert [cell["id"] for cell in serialized["cells"]] == [cell["id"] for cell in cells]

    imported = decode_ipynb(json.dumps(serialized).encode("utf-8"))

    assert [cell["type"] for cell in imported] == ["markdown", "code"]
    assert [cell["id"] for cell in imported] == [cell["id"] for cell in cells]
    assert imported[0]["source"] == "# Notes\nA short explanation."
    assert imported[1]["source"] == "answer = 6 * 7\nanswer"
    assert imported[1]["outputs"] == []
    assert imported[1]["execution_count"] is None


def test_import_repairs_missing_invalid_and_duplicate_cell_ids():
    document = {"nbformat": 4, "cells": [
        {"cell_type": "code", "id": "valid_123", "source": "1"},
        {"cell_type": "code", "id": "valid_123", "source": "2"},
        {"cell_type": "markdown", "id": "../invalid", "source": "note"},
        {"cell_type": "code", "source": "3"},
    ]}
    imported = decode_ipynb(json.dumps(document).encode())
    exported = encode_ipynb(imported)
    ids = [cell["id"] for cell in exported["cells"]]
    assert ids[0] == "valid_123"
    assert len(set(ids)) == 4
    assert all(value.startswith("cell-") for value in ids[1:])


@pytest.mark.parametrize(
    "document",
    [
        {"nbformat": 3, "cells": []},
        {"nbformat": 4, "cells": [{"cell_type": "raw", "source": "x"}]},
        {"nbformat": 4, "cells": [{"cell_type": "code", "source": [1, 2]}]},
    ],
)
def test_import_rejects_unsupported_or_malformed_notebooks(document):
    with pytest.raises(ValueError):
        decode_ipynb(json.dumps(document).encode("utf-8"))


def test_kernel_keeps_state_between_cells_and_captures_python_results():
    kernel = NotebookKernel()
    try:
        first = kernel.execute("answer = 6 * 7\nprint('computed')\nanswer")
        second = kernel.execute("answer * 2")

        assert first["ok"] is True
        assert any(item.get("text") == "computed\n" for item in first["outputs"])
        assert first["outputs"][-1]["text"] == "42"
        assert second["outputs"][-1]["text"] == "84"
    finally:
        kernel.close()


def test_kernel_renders_dataframes_and_recovers_after_cell_error():
    kernel = NotebookKernel()
    try:
        shown = kernel.execute("display(pd.DataFrame({'x': [1, 2], 'y': ['a', 'b']}))")
        failed = kernel.execute("raise ValueError('intentional')")
        recovered = kernel.execute("2 + 3")

        table = next(item for item in shown["outputs"] if item["kind"] == "table")
        assert table["columns"] == ["x", "y"]
        assert table["rows"] == [[1, "a"], [2, "b"]]
        assert failed["ok"] is False
        assert "ValueError: intentional" in failed["outputs"][-1]["text"]
        assert recovered["ok"] is True
        assert recovered["outputs"][-1]["text"] == "5"
    finally:
        kernel.close()


@pytest.mark.parametrize(
    ("source", "corrected"),
    [
        ('pritn("pritn")', 'print("pritn")'),
        ('pd.read_cvs("data.csv")', 'pd.read_csv("data.csv")'),
        ("for item in [1, 2]\n    print(item)", "for item in [1, 2]:\n    print(item)"),
    ],
)
def test_kernel_suggests_reviewable_python_fixes_without_applying_them(source, corrected):
    kernel = NotebookKernel()
    try:
        result = kernel.execute(source)
        error = next(item for item in result["outputs"] if item["kind"] == "error")

        assert result["ok"] is False
        assert error["corrected_source"] == corrected
        assert error["suggestion"]
        assert kernel.execute("'original code was not rerun'")["ok"] is True
    finally:
        kernel.close()


def test_kernel_does_not_guess_a_fix_for_an_unrelated_name_error():
    kernel = NotebookKernel()
    try:
        result = kernel.execute("x")
        error = next(item for item in result["outputs"] if item["kind"] == "error")

        assert result["ok"] is False
        assert "not defined" in error["suggestion"]
        assert "corrected_source" not in error
    finally:
        kernel.close()


@pytest.mark.parametrize(
    "source",
    [
        "train_test_split(features, target, test_size=0.2)",
        "train_test_spllit(features, target, test_size=0.2)",
    ],
)
def test_kernel_suggests_import_for_a_common_unavailable_ml_symbol(source):
    kernel = NotebookKernel()
    try:
        result = kernel.execute("train_test_split(features, target, test_size=0.2)")
        error = next(item for item in result["outputs"] if item["kind"] == "error")

        assert error["corrected_source"] == (
            "from sklearn.model_selection import train_test_split\n\n"
            "train_test_split(features, target, test_size=0.2)"
        )
        assert "scikit-learn" in error["suggestion"] or "Did you mean" in error["suggestion"]
    finally:
        kernel.close()


def test_kernel_exposes_data_cleaning_commands_and_returns_transformed_frame():
    kernel = NotebookKernel()
    try:
        result = kernel.execute(
            "df = pd.DataFrame({'age': [10.0, None, 30.0]})\n"
            "df = ml.fill_missing(df, 'age', strategy='median')\n"
            "df"
        )
        table = next(item for item in result["outputs"] if item["kind"] == "table")

        assert result["ok"] is True
        assert table["rows"] == [[10.0], [20.0], [30.0]]
    finally:
        kernel.close()


def test_kernel_executes_every_documented_ml_preparation_command():
    kernel = NotebookKernel()
    try:
        setup = kernel.execute(
            "df = pd.DataFrame({"
            "'age': [10.0, None, 30.0, 40.0, 1000.0], "
            "'city': ['North', None, 'South', 'North', 'South'], "
            "'date': ['2026-01-01', '2026-01-02', '2026-01-03', '2026-01-04', '2026-01-05'], "
            "'flag': [True, False, None, True, False], 'id': [1, 2, 3, 4, 5]})"
        )
        assert setup["ok"] is True

        commands = [
            "ml.drop_column(df, 'id')",
            "ml.keep_columns(df, ['age', 'city'])",
            "ml.fill_missing(df, strategy='auto')",
            "ml.fill_missing(df, 'age', strategy='mean')",
            "ml.fill_missing(df, 'age', strategy='median')",
            "ml.fill_missing(df, 'city', strategy='mode')",
            "ml.fill_missing(df, 'city', strategy='constant', value='Unknown')",
            "ml.drop_missing_rows(df, columns=['age'])",
            "ml.replace_values(df, 'city', 'North', 'N')",
            "ml.map_values(df, 'city', {'North': 0, 'South': 1}, unmatched='keep')",
            "ml.rename_column(df, 'city', 'place')",
            "ml.remove_duplicates(pd.concat([df, df.iloc[[0]]], ignore_index=True))",
            "ml.normalize(df, 'age', method='minmax')",
            "ml.normalize(df, 'age', method='standard')",
            "ml.normalize(df, 'age', method='robust')",
            "ml.convert_type(df, 'age', 'numeric')",
            "ml.convert_type(df, 'age', 'integer')",
            "ml.convert_type(df, 'city', 'string')",
            "ml.convert_type(df, 'city', 'category')",
            "ml.convert_type(df, 'date', 'datetime')",
            "ml.convert_type(df, 'flag', 'boolean')",
            "ml.one_hot_encode(df, 'city')",
            "ml.cap_outliers(df, ['age'])",
            "ml.drop_outliers(df, ['age'])",
            "ml.log_transform(df, ['age'])",
            "ml.help('fill_missing')",
            "ml.help()",
        ]
        for command in commands:
            result = kernel.execute(command)
            assert result["ok"] is True, f"{command}: {result['outputs']}"
            assert result["outputs"], command
    finally:
        kernel.close()


def test_kernel_runs_core_notebook_libraries_and_renders_seaborn_plot():
    kernel = NotebookKernel()
    try:
        result = kernel.execute(
            "import seaborn as sns\n"
            "import statsmodels.api as sm\n"
            "model = sm.OLS([1.0, 2.0, 3.0], [[1.0], [2.0], [3.0]]).fit()\n"
            "sns.histplot([1, 2, 2, 3])\n"
            "model.rsquared"
        )

        assert result["ok"] is True, result["outputs"]
        assert any(item["kind"] == "image" for item in result["outputs"])
        assert any("1.0" in item.get("text", "") for item in result["outputs"])
    finally:
        kernel.close()


def test_kernel_suggests_import_alias_and_missing_package_install_step():
    kernel = NotebookKernel()
    try:
        # Simulate an unavailable optional package inside this temporary kernel.
        kernel.execute("import sys\nsys.modules['xgboost'] = None")
        alias = next(item for item in kernel.execute("sns") ["outputs"] if item["kind"] == "error")
        missing = next(item for item in kernel.execute("import xgboost") ["outputs"] if item["kind"] == "error")

        assert alias["corrected_source"] == "import seaborn as sns\n\nsns"
        assert "alias" in alias["suggestion"]
        assert "xgboost" in missing["suggestion"]
        assert "-m pip install xgboost" in missing["suggestion"]
    finally:
        kernel.close()


def test_kernel_suggests_correct_export_for_a_misspelled_import():
    kernel = NotebookKernel()
    try:
        error = next(
            item for item in kernel.execute(
                "from sklearn.model_selection import train_test_splitt"
            )["outputs"] if item["kind"] == "error"
        )

        assert "Did you mean `train_test_split`" in error["suggestion"]
        assert error["corrected_source"] == (
            "from sklearn.model_selection import train_test_split"
        )
    finally:
        kernel.close()


@pytest.mark.parametrize("source", [
    "pip install matplotlib",
    "!pip install matplotlib",
    "%pip install matplotlib",
    "pip install --upgrade matplotlib",
])
def test_kernel_turns_install_command_for_installed_library_into_import(source):
    kernel = NotebookKernel()
    try:
        error = next(item for item in kernel.execute(source)["outputs"] if item["kind"] == "error")

        assert "terminal command, not Python code" in error["suggestion"]
        assert "already installed" in error["suggestion"]
        assert "preloaded" in error["suggestion"]
        assert error["corrected_source"] == "import matplotlib.pyplot as plt"
    finally:
        kernel.close()


def test_kernel_suggests_the_python_import_name_for_an_installed_package_alias():
    kernel = NotebookKernel()
    try:
        error = next(item for item in kernel.execute("pip install pillow")["outputs"] if item["kind"] == "error")

        assert "already installed" in error["suggestion"]
        assert error["corrected_source"] == "from PIL import Image"
    finally:
        kernel.close()


def test_kernel_shows_where_to_install_a_missing_package_from_a_cell_error():
    kernel = NotebookKernel()
    try:
        kernel.execute("import sys\nsys.modules['xgboost'] = None")
        error = next(item for item in kernel.execute("pip install xgboost")["outputs"] if item["kind"] == "error")

        assert "terminal command, not Python code" in error["suggestion"]
        assert "PowerShell" in error["suggestion"]
        assert "-m pip install xgboost" in error["suggestion"]
        assert "restart the Code Lab kernel" in error["suggestion"]
        assert error["install_package"] == "xgboost"
        assert "corrected_source" not in error
    finally:
        kernel.close()


@pytest.mark.parametrize("name", ["xgboost", "scikit-learn", "Pillow_2", "statsmodels"])
def test_package_name_accepts_plain_distribution_names(name):
    assert validate_package_name(name) == name


@pytest.mark.parametrize("name", ["-r requirements.txt", "https://example.test/pkg.whl", "name==1.0", "two packages", ""])
def test_package_name_rejects_pip_flags_urls_versions_and_multiple_names(name):
    with pytest.raises(ValueError):
        validate_package_name(name)


def test_package_installer_calls_active_interpreter_without_a_shell(monkeypatch):
    import mlstudio.code_lab as code_lab

    class FakeProcess:
        stdout = io.StringIO("Successfully installed example-lib-1.0\n")
        returncode = 0

        def poll(self):
            return self.returncode

    calls = []

    def fake_popen(command, **options):
        calls.append((command, options))
        return FakeProcess()

    monkeypatch.setattr(code_lab.subprocess, "Popen", fake_popen)
    result = install_python_package("example-lib")

    assert result["ok"] is True
    assert "Successfully installed" in result["output"]
    command, options = calls[0]
    assert command[:4] == [code_lab.sys.executable, "-m", "pip", "install"]
    assert command[-1] == "example-lib"
    assert "shell" not in options
    assert options["stdin"] == code_lab.subprocess.DEVNULL


def test_package_installer_rejects_frozen_runtime(monkeypatch):
    import mlstudio.code_lab as code_lab

    monkeypatch.setattr(code_lab.sys, "frozen", True, raising=False)
    with pytest.raises(ValueError, match="cannot install"):
        install_python_package("example-lib")


def test_kernel_maps_binary_yes_no_values_and_preserves_missing():
    kernel = NotebookKernel()
    try:
        result = kernel.execute(
            "df = pd.DataFrame({'RainTomorrow': ['No', 'Yes', None]})\n"
            "df = ml.map_values(df, 'RainTomorrow', {'No': 0, 'Yes': 1})\n"
            "df"
        )
        table = next(item for item in result["outputs"] if item["kind"] == "table")
        assert result["ok"] is True
        assert table["rows"] == [[0.0], [1.0], [None]]
    finally:
        kernel.close()


def test_kernel_suggests_correct_ml_command_and_option_names():
    kernel = NotebookKernel()
    try:
        misspelled_command = kernel.execute("ml.fill_mising(df, 'age', strategy='median')")
        command_error = next(item for item in misspelled_command["outputs"] if item["kind"] == "error")
        misspelled_option = kernel.execute("ml.fill_missing(pd.DataFrame({'age': [None, 2]}), 'age', strategy='medain')")
        option_error = next(item for item in misspelled_option["outputs"] if item["kind"] == "error")

        assert command_error["corrected_source"] == "ml.fill_missing(df, 'age', strategy='median')"
        assert "Did you mean `fill_missing`" in command_error["suggestion"]
        assert "Did you mean `median`" in option_error["suggestion"]
    finally:
        kernel.close()


def test_kernel_previews_corrections_for_misspelled_ml_columns_and_options():
    kernel = NotebookKernel()
    try:
        bad_column = "df = pd.DataFrame({'age': [None, 2]})\ndf = ml.fill_missing(df, 'agge', strategy='median')"
        column_error = next(item for item in kernel.execute(bad_column)["outputs"] if item["kind"] == "error")
        bad_option = "df = pd.DataFrame({'age': [None, 2]})\ndf = ml.fill_missing(df, 'age', strategy='medain')"
        option_error = next(item for item in kernel.execute(bad_option)["outputs"] if item["kind"] == "error")

        assert column_error["corrected_source"] == bad_column.replace("'agge'", "'age'")
        assert option_error["corrected_source"] == bad_option.replace("'medain'", "'median'")
    finally:
        kernel.close()


def test_bridge_runs_cells_as_background_jobs_and_keeps_kernel_state(tmp_path):
    app = QApplication.instance() or QApplication([])
    controller = MainWindow(tmp_path)
    bridge = StudioBridge(controller)
    cell_id = bridge.code_cells[0]["id"]

    def run(source):
        previously_saved = bridge.code_cells[0]["source"]
        bridge.command("code_run_cell", json.dumps({"id": cell_id, "source": source}))
        assert controller.busy
        assert bridge.code_cells[0]["source"] == previously_saved
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if not controller.busy else None)
        timer.start(10)
        QTimer.singleShot(20_000, loop.quit)
        loop.exec()
        timer.stop()
        assert not controller.busy
        assert bridge.code_cells[0]["source"] == source
        return bridge.code_cells[0]

    try:
        first = run("number = 21\nnumber")["outputs"][-1]["text"]
        second = run("number * 2")
        assert first == "21"
        assert second["outputs"][-1]["text"] == "42"

        bridge.command("code_run_cell", json.dumps({"id": cell_id, "source": "while True: pass"}))
        QTimer.singleShot(250, controller.cancel_background)
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if not controller.busy else None)
        timer.start(10)
        QTimer.singleShot(10_000, loop.quit)
        loop.exec()
        timer.stop()
        assert not controller.busy
        assert not bridge.code_kernel.running
        recovered = run("6 * 7")
        assert recovered["outputs"][-1]["text"] == "42"
    finally:
        bridge.close()
        controller.close()


def test_exporting_edited_code_drops_stale_cell_outputs(tmp_path):
    app = QApplication.instance() or QApplication([])
    controller = MainWindow(tmp_path)
    bridge = StudioBridge(controller)
    try:
        cell = bridge.code_cells[0]
        cell.update(source="answer = 1", outputs=[{"kind": "text", "text": "1"}], execution_count=1)
        bridge._sync_code_cells([{"id": cell["id"], "type": "code", "source": "answer = 2"}])
        assert bridge.code_cells[0]["outputs"] == []
        assert bridge.code_cells[0]["execution_count"] is None

        bridge.code_cells[0].update(outputs=[{"kind": "text", "text": "2"}], execution_count=2)
        bridge._sync_code_cells([{"id": cell["id"], "type": "code", "source": "answer = 2"}])
        assert bridge.code_cells[0]["outputs"] == [{"kind": "text", "text": "2"}]
    finally:
        bridge.close()
        controller.close()
