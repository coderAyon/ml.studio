import csv
from zipfile import ZipFile

import pandas as pd
import pytest

from mlstudio.toolkit_runtime import find_installation, snapshot_dataset, launch_spec


def test_discovery_requires_toolkit_and_its_runtime(tmp_path):
    assert find_installation("orange", [tmp_path]) is None
    (tmp_path / "python.exe").touch()
    assert find_installation("orange", [tmp_path]) is None
    canvas=tmp_path / "Lib/site-packages/Orange/canvas/__main__.py"
    canvas.parent.mkdir(parents=True)
    canvas.touch()
    assert find_installation("orange", [tmp_path]).root == tmp_path
    jar = tmp_path / "weka.jar"
    jar.touch()
    java=tmp_path / "jre/bin/javaw.exe"
    java.parent.mkdir(parents=True)
    java.touch()
    assert find_installation("weka", [tmp_path]) is None
    with ZipFile(jar, "w") as archive:
        archive.writestr("weka/gui/explorer/Explorer.class", b"")
        archive.writestr("weka/gui/GUIChooserApp.class", b"")
        archive.writestr("weka/core/version.txt", "3-8-7")
    weka=find_installation("weka", [tmp_path])
    assert weka.executable == java
    assert weka.version == "3.8.7"
    assert launch_spec(weka,"explorer",tmp_path / "a & b.arff")[0][-1] == str(tmp_path / "a & b.arff")
    with pytest.raises(ValueError):
        launch_spec(weka,"arbitrary-class",None)
    with pytest.raises(ValueError):
        launch_spec(weka, "explorer", tmp_path / "other.model")
    with pytest.raises(ValueError):
        launch_spec(weka, "experimenter", tmp_path / "data.arff")


def test_toolkit_snapshots_preserve_source_and_class_roles(tmp_path):
    from mlstudio.arff_io import load_arff
    frame=pd.DataFrame({"target":[0,1,1], "shape":["round","long",None], "measure":[1.5,float("nan"),3.]})
    before=frame.copy(deep=True)
    arff=snapshot_dataset(frame,tmp_path,"record","weka","target","classification")
    converted=load_arff(arff)
    assert list(converted)==["shape","measure","target"]
    assert list(converted.target.cat.categories)==["0","1"]
    assert pd.isna(converted.measure.iloc[1])
    tab=snapshot_dataset(frame,tmp_path,"record","orange","target","classification")
    with tab.open(encoding="utf-8",newline="") as stream:
        names,types,roles,*rows=csv.reader(stream,delimiter="\t")
    assert names==list(frame) and roles==["class","",""]
    assert types==["discrete","discrete","continuous"]
    assert rows[1]==["1","long",""]
    assert tab!=snapshot_dataset(frame,tmp_path,"record","orange","target","regression")
    pd.testing.assert_frame_equal(before,frame)


def test_orange_exchange_preserves_empty_rows_and_source_strings(tmp_path):
    frame = pd.DataFrame({"a": [None, 0], "category": [None, "a\tb"]})
    path = snapshot_dataset(frame, tmp_path, "rows", "orange")
    with path.open(encoding="utf-8", newline="") as stream:
        *headers, first, second = csv.reader(stream, delimiter="\t")
    assert headers[-1] == ["", ""]
    assert first == ["?", ""] and second == ["0.0", "a\tb"]
    with pytest.raises(ValueError, match="Orange's tab reader"):
        snapshot_dataset(pd.DataFrame({"category": ["OK", "NA"]}), tmp_path, "rows", "orange")


def test_exchange_rejects_incompatible_inputs_before_creating_files(tmp_path):
    records = pd.DataFrame({"x": [1, float("inf")], "answer": ["rain", "sun"]})
    with pytest.raises(ValueError, match="infinite"):
        snapshot_dataset(records, tmp_path, "rows", "weka")
    with pytest.raises(ValueError, match="numeric outcome"):
        snapshot_dataset(records[["answer"]], tmp_path, "rows", "orange", "answer", "regression")
    assert not list(tmp_path.iterdir())


def test_exchange_keeps_large_class_ids_distinct_and_rejects_lossy_measurements(tmp_path):
    records = pd.DataFrame({"id": [2**53, 2**53 + 1], "value": [4, 7]})
    for engine in ("orange", "weka"):
        with pytest.raises(ValueError, match="precision"):
            snapshot_dataset(records, tmp_path, "values", engine)
        path = snapshot_dataset(records, tmp_path, "classes", engine, "id", "classification")
        assert str(2**53 + 1) in path.read_text(encoding="utf-8")


def test_orange_receives_only_dataset_files_and_its_own_runtime(tmp_path, monkeypatch):
    from mlstudio.toolkit_runtime import Installation
    root = tmp_path / "Installed Orange"
    installation = Installation("orange", root, root/"python.exe", "3")
    monkeypatch.setenv("QT_PLUGIN_PATH", "host-plugins")
    monkeypatch.setenv("PYTHONPATH", "host-packages")
    with pytest.raises(ValueError, match="tab"):
        launch_spec(installation, "canvas", tmp_path/"model.pkl")
    args, env = launch_spec(installation, "canvas", tmp_path/"data.tab")
    assert args[:2] == [str(installation.executable), "-I"]
    assert args[-1] == str(tmp_path/"data.tab")
    assert "QT_PLUGIN_PATH" not in env and "PYTHONPATH" not in env
