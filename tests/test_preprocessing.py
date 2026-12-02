"""Evidence and transformation tests for the dedicated preprocessing workspace."""
import json
import numpy as np
import pandas as pd
import pytest
from mlstudio.data import Transformation
from mlstudio.preprocessing import inspect_finding, preview_change, apply_operation, iqr_evidence, EXPLORATORY_OPERATIONS


def sample():
    return pd.DataFrame({"value": [1., 2., 3., 4., 5., 6., 100., np.inf, np.nan],
                         "label": [" A", "a", "b", "c", "d", "e", "f", "g", None]},
                        index=[8, 8, 14, 2, 22, 25, 31, 32, 40])


def finding(title, columns, count=1):
    return {"id": "f1", "title": title, "columns": columns, "count": count,
            "method": "test method", "explanation": "Explanation", "recommendation": "Review", "risk": "Caution"}


def test_numeric_range_preview_replay_and_undo_keep_the_same_records():
    from mlstudio.data import DatasetVersions

    base = 2**53
    frame = pd.DataFrame({"id": pd.array([base, base+1, base+2, None], dtype="Int64"),
                          "label": list("abcd")}, index=[8, 8, 15, 3])
    rule = json.dumps({"lower": str(base+1), "upper": str(base+2), "keep_missing": True})
    preview = preview_change(frame, "Filter numeric range", "id", rule)
    assert preview["before"]["positions"] == [1]
    assert preview["before"]["data"][0][0] == str(base)
    assert preview["after"]["data"][0][0] == str(base+1)
    assert preview["summary"]["removed_rows"] == 1
    assert not preview["exploratory"]
    versions = DatasetVersions(frame)
    versions.apply(Transformation(**preview["operation"]))
    assert versions.current.label.tolist() == ["b", "c", "d"]
    versions.undo()
    pd.testing.assert_frame_equal(versions.current, frame)
    versions.redo()
    assert versions.current.label.tolist() == ["b", "c", "d"]


@pytest.mark.parametrize("rule", [{}, {"lower": 2, "upper": 1}, {"upper": "NaN"},
                                  {"lower": True}, {"lower": 1, "keep_missing": "yes"}])
def test_numeric_range_rejects_invalid_rules(rule):
    with pytest.raises(ValueError, match="bound|missing"):
        apply_operation(sample(), "Filter numeric range", "value", json.dumps(rule))


def test_numeric_filter_accepts_one_sided_bounds_and_rejects_non_numeric_columns():
    frame = sample()
    kept = apply_operation(frame, "Filter numeric range", "value", '{"upper": 2}')
    assert kept.value.tolist() == [1., 2.]
    with pytest.raises(ValueError, match="numeric column"):
        apply_operation(frame, "Filter numeric range", "label", '{"lower": 1}')
    with pytest.raises(ValueError, match="remove every row"):
        apply_operation(frame, "Filter numeric range", "value", '{"upper": 0}')


def test_outlier_evidence_has_exact_positions_and_original_index():
    frame = sample()
    result = inspect_finding(frame, finding("Potential outliers", ["value"]))
    assert result["affected_count"] == 1
    assert result["preview"]["positions"] == [7]
    assert result["preview"]["index"] == ["31"]
    assert result["preview"]["data"][0][0] == 100.
    assert result["bounds"][0]["q1"] == 2.5 and result["bounds"][0]["q3"] == 5.5
    assert result["bounds"][0]["lower"] == -2. and result["bounds"][0]["upper"] == 10.
    assert result["bounds"][0]["finite_count"] == 7
    assert result["bounds"][0]["infinite_count"] == 1
    assert result["actions"] == ["Cap outliers (IQR)", "Remove outlier rows (IQR)"]
    json.dumps(result, allow_nan=False)
    pd.testing.assert_frame_equal(frame, sample())


def test_outlier_cap_remove_previews_are_aligned_truthfully_and_no_mutation():
    frame = sample()
    cap = preview_change(frame, "Cap outliers (IQR)", "value")
    assert cap["before"]["positions"] == cap["after"]["positions"] == [7]
    assert cap["before"]["data"][0][0] == 100.
    assert cap["after"]["data"][0][0] == 10.
    assert cap["summary"]["changed_cells"] == 1 and cap["summary"]["affected_rows"] == 1
    assert cap["summary"]["outliers_after_original_bounds"] == 0
    assert cap["exploratory"] and cap["aligned_rows"]
    proposed = apply_operation(frame, "Cap outliers (IQR)", "value")
    assert np.isinf(proposed.value.iloc[7]) and pd.isna(proposed.value.iloc[8])
    remove = preview_change(frame, "Remove outlier rows (IQR)", "value")
    assert remove["summary"]["removed_rows"] == 1 and not remove["aligned_rows"]
    assert len(apply_operation(frame, "Remove outlier rows (IQR)", "value")) == 8
    assert "not aligned" in remove["after_scope"]
    pd.testing.assert_frame_equal(frame, sample())
    json.dumps(cap, allow_nan=False)


def test_missing_infinity_whitespace_and_duplicate_evidence():
    frame = sample()
    missing = inspect_finding(frame, finding("Missing values", ["value"]))
    assert missing["affected_count"] == 1 and missing["preview"]["positions"] == [9]
    assert missing["automatic_training"]
    assert missing["actions"] == ["Fill missing", "Drop missing rows"]
    infinity = inspect_finding(frame, finding("Infinite numeric values", ["value"]))
    assert infinity["preview"]["data"][0][0] == "Infinity"
    assert infinity["preview"]["positions"] == [8]
    whitespace = inspect_finding(frame, finding("Surrounding whitespace", ["label"]))
    assert whitespace["preview"]["positions"] == [1]
    trimmed = preview_change(frame, "Trim whitespace", "label")
    assert trimmed["after"]["data"][0][0] == "A"
    assert trimmed["summary"]["changed_cells"] == 1
    duplicated = pd.DataFrame({"a": [1, 1, 2, 1]}, index=[7, 7, 2, 7])
    evidence = inspect_finding(duplicated, finding("Repeated rows", ["a"], 2))
    assert evidence["affected_count"] == 2 and evidence["preview"]["positions"] == [2, 4]
    assert preview_change(duplicated, "Remove duplicates")["summary"]["after_duplicates"] == 0


def test_nullable_integer_cap_dtype_and_zero_iqr():
    frame = pd.DataFrame({"x": pd.Series([1, 1, 1, 1, 100, pd.NA], dtype="Int64")})
    result = apply_operation(frame, "Cap outliers (IQR)", "x")
    assert result.x.iloc[4] == 1. and pd.isna(result.x.iloc[5])
    assert str(result.x.dtype) == "float64"
    assert iqr_evidence(frame, "x")[1]["iqr"] == 0.
    assert "Cap outliers (IQR)" in EXPLORATORY_OPERATIONS
    assert "Remove outlier rows (IQR)" in EXPLORATORY_OPERATIONS
    constant = pd.DataFrame({"x": pd.Series([5, 5, 5], dtype="Int64")})
    pd.testing.assert_frame_equal(apply_operation(constant, "Cap outliers (IQR)", "x"), constant)
    large = pd.DataFrame({"x": pd.Series([1, 1, 1, 1, 2**62], dtype="Int64")})
    with pytest.raises(ValueError, match="floating-point"):
        apply_operation(large, "Cap outliers (IQR)", "x")


def test_drop_missing_rows_in_one_column_or_all_columns():
    frame = pd.DataFrame({"x": [None, 1, 2], "y": [1, None, 3]})
    one = preview_change(frame, "Drop missing rows", "x")
    assert one["summary"]["removed_rows"] == 1
    assert len(apply_operation(frame, "Drop missing rows")) == 1
    assert not one["exploratory"]
    with pytest.raises(ValueError, match="every row"):
        apply_operation(pd.DataFrame({"x": [None]}), "Drop missing rows", "x")


def test_context_findings_do_not_claim_bad_rows_and_categories_are_exact():
    frame = pd.DataFrame({"label": ["Alpha", "alpha", "Beta", "gamma ", None]})
    categories = inspect_finding(frame, finding("Equivalent category labels", ["label"], 4))
    assert categories["affected_count"] == 2 and categories["reported_count"] == 4
    assert categories["preview"]["positions"] == [1, 2]
    context = inspect_finding(frame, finding("Small dataset", [], 5))
    assert context["affected_count"] is None and not context["exact_mask"]
    assert "context" in context["scope"]
    with pytest.raises(ValueError):inspect_finding(frame, finding("Missing values", ["absent"]))


def test_preview_limits_and_unsafe_or_impossible_changes():
    frame = pd.DataFrame({"x": [np.nan] * 40, "label": ["long" * 400] * 40})
    missing = inspect_finding(frame, finding("Missing values", ["x"], 40))
    assert missing["affected_count"] == 40 and len(missing["preview"]["data"]) == 30
    assert missing["preview"]["truncated_cells"] == 30
    assert len(missing["preview"]["data"][0][1]) == 1000
    with pytest.raises(ValueError, match="finite"):
        apply_operation(frame, "Cap outliers (IQR)", "x")
    with pytest.raises(ValueError, match="numeric"):
        apply_operation(frame, "Cap outliers (IQR)", "label")
    with pytest.raises(ValueError, match="every row or column"):
        apply_operation(pd.DataFrame({"x": [1]}), "Drop columns", "x")
    with pytest.raises(ValueError):apply_operation(frame, "Arbitrary operation", "x")
    with pytest.raises(ValueError):apply_operation(frame, "Trim whitespace", "absent")


@pytest.mark.parametrize('method', ['minmax', 'standard', 'robust', 'maxabs'])
def test_normalization_preview_saves_reversible_fitted_parameters(method):
    from mlstudio.data import DatasetVersions, Transformation
    from mlstudio.training_prep import assert_evaluation_ready

    original = pd.DataFrame({'measurement': [1., 2., 4., 8.], 'target': ['a', 'a', 'b', 'b']})
    preview = preview_change(original, 'Normalize feature', 'measurement', json.dumps({'method': method}))
    normalization = Transformation(**preview['operations'][0])
    normalized = normalization.preview(original)
    assert normalized['measurement'].notna().all()
    assert json.loads(normalization.value)['method'] == method
    assert preview['summary']['after_missing'] == 0

    versions = DatasetVersions(original)
    versions.apply(normalization)
    with pytest.raises(ValueError, match='full-data learned transformation'):
        assert_evaluation_ready(versions)

    inverse = Transformation('De-normalize feature', ['measurement'], normalization.value)
    restored = inverse.preview(normalized)
    np.testing.assert_allclose(restored['measurement'], original['measurement'])
    versions.apply(inverse)
    assert_evaluation_ready(versions)
    pd.testing.assert_frame_equal(original, pd.DataFrame({'measurement': [1., 2., 4., 8.], 'target': ['a', 'a', 'b', 'b']}))


def test_discretization_and_one_hot_encoding_preserve_missing_as_a_category():
    frame = pd.DataFrame({'measurement': [1., 2., 3., 4., 5., 6., 7., 8.],
                          'color': ['red', 'blue', None, 'red', 'blue', 'red', 'blue', 'red'],
                          'target': [0, 1] * 4})
    binned = preview_change(frame, 'Discretize feature', 'measurement', json.dumps({'method': 'quantile', 'bins': 4}))
    assert binned['type_changes'][0]['after'].startswith('category')
    assert set(binned['after']['data'][i][0] for i in range(len(binned['after']['data']))) <= {'Q1', 'Q2', 'Q3', 'Q4'}

    encoded = preview_change(frame, 'One-hot encode', 'color', '{}')
    proposed = Transformation(**encoded['operations'][0]).preview(frame)
    assert set(proposed.columns) == {'measurement', 'color = blue', 'color = red', 'color = nan', 'target'}
    assert proposed[['color = blue', 'color = red', 'color = nan']].sum(axis=1).tolist() == [1] * len(frame)
    assert encoded['summary']['after_columns'] == len(frame.columns) + 2


def test_one_hot_encoding_keeps_mixed_and_missing_category_labels_unique():
    frame = pd.DataFrame({'category': ['1', 1, 'nan', None], 'target': [0, 1, 0, 1]})
    preview = preview_change(frame, 'One-hot encode', 'category', '{}')
    proposed = Transformation(**preview['operations'][0]).preview(frame)
    names = [name for name in proposed if name.startswith('category = ')]
    assert len(names) == 4
    assert len(set(names)) == 4
    assert proposed[names].sum(axis=1).tolist() == [1, 1, 1, 1]


def test_saved_inverse_scaling_tracks_renames_and_is_cleared_when_feature_is_replaced():
    from mlstudio.preprocessing import active_normalizations

    params = json.dumps({'method': 'minmax', 'column': 'measurement', 'center': 2., 'scale': 4.})
    log = [
        {'operation': 'Normalize feature', 'columns': ['measurement'], 'value': params},
        {'operation': 'Rename column', 'columns': ['measurement'], 'value': 'measure'},
    ]
    active = active_normalizations(log)
    assert list(active) == ['measure']
    assert active['measure']['column'] == 'measure'
    assert active_normalizations(log + [
        {'operation': 'One-hot encode', 'columns': ['measure'], 'value': '{}'},
    ]) == {}


def test_row_randomization_is_seeded_and_feature_removal_is_explicit():
    frame = pd.DataFrame({'id': range(10), 'sparse': [None] * 6 + [1, 2, 3, 4],
                          'constant': ['x'] * 10, 'target': [0, 1] * 5})
    shuffled = preview_change(frame, 'Randomize rows', value=json.dumps({'seed': 17}))
    result = Transformation(**shuffled['operations'][0]).preview(frame)
    pd.testing.assert_frame_equal(result, Transformation(**shuffled['operations'][0]).preview(frame))
    assert shuffled['after_scope'].startswith('Rows are deterministically shuffled')
    assert set(result['id']) == set(frame['id'])

    removed_sparse = apply_operation(frame, 'Remove sparse feature', 'sparse', json.dumps({'minimum_missing_fraction': .5}))
    assert 'sparse' not in removed_sparse
    removed_constant = apply_operation(frame, 'Remove constant feature', 'constant', '{}')
    assert 'constant' not in removed_constant
    with pytest.raises(ValueError, match='below the selected'):
        apply_operation(frame, 'Remove sparse feature', 'id', json.dumps({'minimum_missing_fraction': .5}))
    with pytest.raises(ValueError, match='not constant'):
        apply_operation(frame, 'Remove constant feature', 'id', '{}')


def test_smart_clean_handles_mixed_numeric_text_case_duplicates_and_missing():
    from mlstudio.data import DatasetVersions
    from mlstudio.preprocessing import preview_smart_clean
    from mlstudio.quality_rules import inspect_smart_clean

    dirty = pd.DataFrame({
        'name': [' rahim ', 'KARIM', 'ayesha', 'RAHIM', None],
        'city': pd.Categorical(['dhaka', 'Dhaka', 'sylhet', 'DHAKA', '  dhaka  ']),
        'age': [25, '30 yrs', 'abc', '25', 'N/A'],
        'salary': ['$1,200', '2,000', None, '1200', 'unknown'],
        'joined': ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-01', '2025-01-05'],
    })
    detected = inspect_smart_clean(dirty)
    assert {item['column'] for item in detected['mixed_numeric']} == {'age', 'salary'}
    assert {item['column'] for item in detected['text_case']} == {'name', 'city'}

    original = dirty.copy(deep=True)
    preview = preview_smart_clean(dirty, {
        'mixed_numeric_mode': 'extract',
        'text_case': 'title',
        'clear_missing_tokens': True,
        'remove_duplicates': True,
        'fill_numeric': 'median',
        'fill_category': 'most_frequent',
    })
    json.dumps(preview, allow_nan=False)
    pd.testing.assert_frame_equal(dirty, original)

    s = preview['summary']
    assert s['before_rows'] == 5
    assert s['after_rows'] == 4
    assert s['removed_rows'] == 1
    assert s['after_missing'] == 0
    assert s['after_duplicates'] == 0
    assert preview['diff']['removed_positions'] == [4]
    assert 'age' in preview['diff']['after_changed'].get('2', [])
    assert 'salary' in preview['diff']['before_changed'].get('1', [])

    versions = DatasetVersions(dirty)
    versions.apply(Transformation(**preview['operations'][0]))
    cleaned = versions.current
    assert cleaned['name'].tolist() == ['Rahim', 'Karim', 'Ayesha', 'Ayesha']
    assert cleaned['city'].tolist() == ['Dhaka', 'Dhaka', 'Sylhet', 'Dhaka']
    assert cleaned['age'].tolist() == [25.0, 30.0, 27.5, 27.5]
    assert cleaned['salary'].tolist() == [1200.0, 2000.0, 1600.0, 1600.0]
    assert cleaned['joined'].tolist() == ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-05']

    # Coerce mode keeps only strict/currency numbers and leaves "30 yrs" as Missing -> filled with median 25.0
    strict = preview_smart_clean(dirty, {'mixed_numeric_mode': 'coerce', 'remove_duplicates': False, 'fill_numeric': 'median'})
    cleaned_strict = Transformation(**strict['operations'][0]).preview(dirty)
    assert cleaned_strict['age'].tolist() == [25.0, 25.0, 25.0, 25.0, 25.0]


def test_standardize_text_case_supports_stray_numbers_and_all_cases():
    frame = pd.DataFrame({'name': ['rahim', '123', 'AYESHA', '?', ' karim  '], 'score': [10, 20, 30, 40, 50]})
    out = Transformation(
        'Standardize text case',
        ['name'],
        json.dumps({'case': 'title', 'trim': True, 'clear_missing_tokens': True, 'clear_numbers': True}),
    ).preview(frame)
    assert out['name'].iloc[0] == 'Rahim'
    assert pd.isna(out['name'].iloc[1])
    assert out['name'].iloc[2] == 'Ayesha'
    assert pd.isna(out['name'].iloc[3])
    assert out['name'].iloc[4] == 'Karim'

    upper = Transformation('Standardize text case', ['name'], json.dumps({'case': 'upper'})).preview(frame)
    assert upper['name'].iloc[0] == 'RAHIM'
