import numpy as np
import pandas as pd
import pytest

from mlstudio.data import DatasetVersions, Transformation, load_csv
from mlstudio.dataset_recipe import review_recipe
from mlstudio.training_prep import assert_evaluation_ready
from mlstudio.workbench_files import portable_graph, read_document, write_document


def step(operation, *columns, enabled=True, **settings):
    return {"operation": operation, "columns": list(columns), "value": settings, "enabled": enabled}


def test_json_import_preserves_64_bit_ids_and_rejects_nested_values(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text('{"records":[{"key":9007199254740993,"note":"yes"},{"note":"no"}]}', encoding="utf8")
    records = load_csv(path)
    assert records["key"].iloc[0] == 9007199254740993
    assert records["key"].isna().sum() == 1
    path.write_text('[{"a": {"nested": true}}]', encoding="utf8")
    with pytest.raises(ValueError, match="Flatten"):
        load_csv(path)
    path.write_text('[{"a": 1, "a": 2}]', encoding="utf8")
    with pytest.raises(ValueError, match="Repeated"):
        load_csv(path)


def test_excel_and_tsv_import_use_same_data_service(tmp_path):
    data = pd.DataFrame({"x": [1, 2], "class": ["yes", "no"]})
    xlsx, tsv = tmp_path/"rows.xlsx", tmp_path/"rows.tsv"
    data.to_excel(xlsx, index=False, engine="openpyxl")
    data.to_csv(tsv, index=False, sep="\t")
    pd.testing.assert_frame_equal(load_csv(xlsx), load_csv(tsv))
    tsv.write_text('measurement\n1,25\n', encoding="utf8")
    assert load_csv(tsv, decimal=",").iat[0,0] == 1.25


def test_pipeline_replay_preserves_input_and_guards_holdout():
    raw = pd.DataFrame({"x": [1., np.nan, 9., 25.], "offset": [2., 3., 4., 5.], "answer": [0, 1, 0, 1]})
    dataset = DatasetVersions(raw)
    recipe = [step("Fill missing", "x", method="median"), step("Transform measurement", "x", method="sqrt"),
              step("Calculate feature", "x", name="combined", operator="+", other="offset"),
              step("Drop columns", "offset", enabled=False)]
    preview = review_recipe(dataset.current_view, recipe, "answer")
    assert preview["steps"][-1]["status"] == "Disabled"
    assert preview["summary"]["after_columns"] == 4
    assert preview["summary"]["after_missing"] == 0
    pd.testing.assert_frame_equal(dataset.current, raw)
    dataset.apply(Transformation(**preview["operations"][0]))
    assert dataset.current["combined"].tolist() == [3., 6., 7., 10.]
    with pytest.raises(ValueError, match="full-data"):
        assert_evaluation_ready(dataset)
    dataset.undo()
    pd.testing.assert_frame_equal(dataset.current, raw)
    dataset.redo()
    assert dataset.index == 1
    scoped = review_recipe(raw, recipe, "answer", selected=1)
    assert scoped["summary"]["after_columns"] == 3
    with pytest.raises(ValueError, match="outcome"):
        review_recipe(raw,[step("Calculate feature","x",operator="+",other="answer",name="leak")],"answer")


def test_graph_definition_carries_types_and_branches_but_reconnects_local_sources(tmp_path):
    graph = {"nodes": {"1":{"type":"Dataset","position":[10,10],"params":{"source":"file","path":"C:/private/name.csv"}},
                       "2":{"type":"Data table","position":[80,80]}}, "edges":[["1","2"]]}
    path = tmp_path / "flow.mlstudio.json"
    write_document(path, "workflow", portable_graph(graph))
    assert "private" not in path.read_text()
    assert read_document(path, "workflow")["edges"] == [["1","2"]]
    with pytest.raises(ValueError, match="recipe"):
        read_document(path, "recipe")


def test_recent_history_is_local_and_deduplicates(tmp_path):
    from mlstudio.storage import Store
    store = Store(tmp_path)
    for name in ["first.csv", "second.csv", "first.csv"]:
        store.remember("dataset", tmp_path / name)
    assert [item["name"] for item in store.recent()["dataset"]] == ["first.csv", "second.csv"]


@pytest.mark.parametrize("kind", ["line","area","density","violin","pca"])
def test_explore_charts_produce_real_evidence(kind):
    from mlstudio.dataset_visuals import build_chart
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [2, 1, 3, 5]})
    columns = ["x","y"] if kind == "pca" else ["x"]
    result, figure = build_chart(frame, {"kind":kind,"columns":columns})
    assert result["table"]["data"]
    assert figure.axes[0].has_data()
    if kind in {"line","area"}:
        assert result["table"]["data"] == [[i,i] for i in range(1,5)]


@pytest.mark.parametrize("method", ["MiniBatch K-Means","OPTICS","Gaussian Mixture","Mean Shift","Spectral Clustering"])
def test_new_clustering_methods_compute_labels(method):
    from sklearn.datasets import make_blobs

    from mlstudio.clustering import study
    values, _ = make_blobs(n_samples=65, centers=[(-2,-2),(2,2)], cluster_std=.2, random_state=42)
    result = study(pd.DataFrame(values,columns=["x","y"]), ["x","y"], method, clusters=2)
    assert len(result["labels"]) == 65
    assert result["metrics"]["groups"] >= 2


def test_linear_svm_and_randomized_search_survive_model_export(tmp_path):
    from sklearn.datasets import load_iris

    from mlstudio.model_io import load_model, save_model
    from mlstudio.training import predict, train
    data = load_iris(as_frame=True).frame.iloc[:100]
    result = train(data, "target", "Linear SVM", tune="random")
    assert result.metrics["Average precision"] > .8
    assert result.metrics["Log loss"] is None
    assert len(result.metadata["tuning"]["candidates"]) == 6
    path = tmp_path / "model.mlmodel"
    save_model(path,result)
    assert np.array_equal(predict(result,data.drop(columns="target")), predict(load_model(path),data.drop(columns="target")))


@pytest.mark.parametrize("method", ["mutual_information", "chi2", "svd", "random_projection"])
def test_new_fold_preparation_survives_model_export(tmp_path, method):
    from sklearn.datasets import load_iris

    from mlstudio.model_io import load_model, save_model
    from mlstudio.training import predict, train
    data = load_iris(as_frame=True).frame
    result = train(data, "target", "Decision Tree",
                   preparation={"feature_selection":method,"selection_k":2,"scaling":"minmax"})
    fitted = result.metadata["fitted_preparation"]
    assert fitted["output_features"] == 2
    if method in {"chi2","mutual_information"}:
        assert fitted["feature_ranking"]["method"] == method
    path = tmp_path / "model.mlmodel"
    save_model(path,result)
    assert len(predict(load_model(path),data.drop(columns="target"))) == 150


def test_fp_growth_produces_the_same_exact_itemsets_and_rules_as_apriori():
    from mlstudio.association import mine_rules
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({str(i):rng.choice(["a","b","c",None],size=200) for i in range(5)})
    options = {"columns":list(frame), "min_support":.05, "min_confidence":.18, "max_length":4}
    apriori = mine_rules(frame, options)
    fp = mine_rules(frame, {**options,"algorithm":"fp_growth"})
    assert len(apriori["frequent_itemsets"]) > 20 and apriori["total_rules"] > 0
    assert apriori["frequent_itemsets"] == fp["frequent_itemsets"]
    assert apriori["rules"] == fp["rules"]


def test_workflow_diagnostics_use_recorded_test_rows():
    from sklearn.datasets import load_iris

    from mlstudio.flow_engine import FlowEngine
    frame = load_iris(as_frame=True).frame.iloc[:100]
    nodes = {str(i):{"type":kind,"position":[0,0]} for i,kind in enumerate(
        ["Dataset","Linear SVM","Confusion matrix","ROC analysis"],1)}
    state = FlowEngine().run({"nodes":nodes,"edges":[["1","2"],["2","3"],["2","4"]]},
                             frame,"target","Linear SVM",None,"sample")
    matrix, roc = (state["nodes"][key] for key in ("3","4"))
    assert matrix["status"] == roc["status"] == "ready"
    assert sum(sum(row[1:]) for row in matrix["table"]["data"]) == 25
    assert roc["table"]["data"][0] == [0.,0.]


def test_result_report_html_and_pdf_export_include_selected_tables(tmp_path):
    from PySide6.QtPdf import QPdfDocument
    from PySide6.QtWidgets import QApplication
    from sklearn.datasets import load_iris

    from mlstudio.result_brief import export_result_pdf, result_report_html
    from mlstudio.training import train

    QApplication.instance() or QApplication([])
    frame = load_iris(as_frame=True).frame.rename(columns={"target": "species<tag>"})
    result = train(frame, "species<tag>", "KNN")

    report = result_report_html(result, selected_metrics=["Accuracy", "Macro F1"])
    assert "species&lt;tag&gt;" in report
    assert "<table" in report and "Holdout Metrics" in report
    assert "Showing 2 selected of" in report
    assert "Macro F1" in report and "Precision (weighted)" not in report

    pdf_path = tmp_path / "evaluation-tables.pdf"
    export_result_pdf(pdf_path, result, selected_metrics=["Accuracy", "Macro F1"])
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
    doc = QPdfDocument()
    doc.load(str(pdf_path))
    assert doc.pageCount() >= 1
    doc.close()


def test_preview_fix_all_clears_fixable_findings_and_protects_target():
    import numpy as np
    import pandas as pd
    import pytest

    from mlstudio.analyzer import analyze
    from mlstudio.data import Transformation
    from mlstudio.preprocessing import preview_fix_all

    rng = np.random.default_rng(11)
    n = 150
    frame = pd.DataFrame({
        "measure": rng.normal(10.0, 2.0, n),
        "skewed": np.exp(rng.normal(0.0, 1.35, n)),
        "label": [" Alpha ", "alpha", "Beta", " beta"] * 37 + ["Alpha", "Beta"],
        "const_col": ["same"] * n,
        "empty_col": [None] * n,
        "target": [0] * 135 + [1] * 15,
    })
    frame.loc[0, "measure"] = np.nan
    frame.loc[2, "measure"] = np.inf
    frame.loc[5, "measure"] = 120.0
    frame.loc[5, "skewed"] = 1.5
    dirty = pd.concat([frame, frame.iloc[[10, 11, 12]]], ignore_index=True)

    before_titles = {issue.title for issue in analyze(dirty)}
    assert {
        "Repeated rows", "Missing values", "Infinite numeric values",
        "Potential outliers", "Skewed numeric distribution", "Empty or constant column",
        "Surrounding whitespace", "Equivalent category labels",
    } <= before_titles

    preview = preview_fix_all(dirty, target="target")
    cleaned = Transformation(**preview["operations"][0]).preview(dirty)
    assert len(cleaned) == 150
    assert "const_col" not in cleaned and "empty_col" not in cleaned
    assert int((cleaned["target"] == 1).sum()) == 15
    assert int(cleaned.isna().sum().sum()) == 0
    assert not cleaned.duplicated().any()

    after_titles = {issue.title for issue in analyze(cleaned) if issue.columns != ["target"]}
    assert not (after_titles & {
        "Repeated rows", "Missing values", "Infinite numeric values",
        "Potential outliers", "Empty or constant column",
        "Surrounding whitespace", "Equivalent category labels", "Skewed numeric distribution",
    })

    with pytest.raises(ValueError, match="No automatically fixable"):
        preview_fix_all(cleaned, target="target")
