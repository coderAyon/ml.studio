"""Cleaning must preview real changed cells, including nominal category domains."""
import json
import pandas as pd
import pytest

from mlstudio.analyzer import analyze
from mlstudio.data import DatasetVersions, Transformation
from mlstudio.preprocessing import inspect_finding, preview_change


@pytest.mark.parametrize('operation,values,categories,expected,changed', [
    ('Trim whitespace', [' A', 'b', None], [' A', 'b', 'unused'], ['A', 'b', None], 1),
    ('Lowercase labels', ['A', 'b', None], ['A', 'b', 'unused'], ['a', 'b', None], 1),
    ('Fill missing', [None, None, None], [], ['Missing'] * 3, 3),
])
def test_nominal_cleaning_preview_apply_undo_redo(operation, values, categories, expected, changed):
    frame = pd.DataFrame({'label': pd.Categorical(values, categories=categories),
                          'untouched': pd.Series([1, None, 3], dtype='Int64')}, index=[0, 1, 2])
    original = frame.copy(deep=True)
    preview = preview_change(frame, operation, 'label')
    assert preview['summary']['changed_cells'] == changed
    assert preview['summary']['affected_rows'] == changed
    json.dumps(preview, allow_nan=False)
    pd.testing.assert_frame_equal(frame, original)
    versions = DatasetVersions(frame)
    versions.apply(Transformation(operation, ['label']))
    assert versions.current.label.astype(object).where(versions.current.label.notna(), None).tolist() == expected
    pd.testing.assert_series_equal(versions.current.untouched, original.untouched)
    applied = versions.current.copy(deep=True)
    versions.undo(); pd.testing.assert_frame_equal(versions.current, original)
    versions.redo(); pd.testing.assert_frame_equal(versions.current, applied)


@pytest.mark.parametrize('method,expected', [
    ('median', 3.0),
    ('mean', 3.25),
    ('most_frequent', 1.0),
    ('constant', -7.5),
])
def test_numeric_missing_fill_method_is_shown_and_applied(method, expected):
    frame = pd.DataFrame({'measurement': [1.0, 2.0, None, 4.0, 6.0]})
    original = frame.copy(deep=True)
    value = json.dumps({'method': method, **({'constant': -7.5} if method == 'constant' else {})})

    preview = preview_change(frame, 'Fill missing', 'measurement', value)

    assert preview['summary']['fill_method'] == {
        'median': 'Median', 'mean': 'Mean', 'most_frequent': 'Most frequent', 'constant': 'Constant'
    }[method]
    assert preview['before']['data'] == [[None]]
    assert preview['after']['data'] == [[expected]]
    assert preview['summary']['before_missing'] == 1
    assert preview['summary']['after_missing'] == 0
    pd.testing.assert_frame_equal(frame, original)

    applied = DatasetVersions(frame)
    applied.apply(Transformation('Fill missing', ['measurement'], value))
    assert applied.current['measurement'].iloc[2] == expected
    assert applied.current['measurement'].isna().sum() == 0


@pytest.mark.parametrize('method,expected', [
    ('most_frequent', 'blue'),
    ('constant', 'unknown'),
])
def test_category_missing_fill_method_is_shown_and_applied(method, expected):
    frame = pd.DataFrame({'color': ['blue', 'red', None, 'blue']})
    value = json.dumps({'method': method, **({'constant': 'unknown'} if method == 'constant' else {})})
    preview = preview_change(frame, 'Fill missing', 'color', value)

    assert preview['summary']['fill_method'] == ('Most frequent' if method == 'most_frequent' else 'Constant')
    assert preview['before']['data'] == [[None]]
    assert preview['after']['data'] == [[expected]]
    assert Transformation('Fill missing', ['color'], value).preview(frame)['color'].iloc[2] == expected


def test_missing_fill_rejects_invalid_constant_and_all_missing_learned_statistic():
    numeric = pd.DataFrame({'x': [1.0, None]})
    with pytest.raises(ValueError, match='finite numeric fill value'):
        Transformation('Fill missing', ['x'], json.dumps({'method': 'constant', 'constant': 'nan'})).preview(numeric)
    with pytest.raises(ValueError, match='no observed values'):
        Transformation('Fill missing', ['x'], json.dumps({'method': 'mean'})).preview(pd.DataFrame({'x': pd.Series([None], dtype='float64')}))


def test_datetime_missing_fill_accepts_a_chosen_date():
    frame = pd.DataFrame({'date': pd.to_datetime(['2026-01-01', None])})
    value = json.dumps({'method': 'constant', 'constant': '2026-02-03'})
    transformed = Transformation('Fill missing', ['date'], value).preview(frame)
    assert transformed['date'].iloc[1] == pd.Timestamp('2026-02-03')


@pytest.mark.parametrize('replacement,expected', [('true', True), ('false', False)])
def test_boolean_missing_fill_accepts_true_or_false_constants(replacement, expected):
    frame = pd.DataFrame({'active': pd.Series([True, pd.NA, False], dtype='boolean')})
    value = json.dumps({'method': 'constant', 'constant': replacement})
    transformed = Transformation('Fill missing', ['active'], value).preview(frame)
    assert transformed['active'].tolist() == [True, expected, False]


@pytest.mark.parametrize('dtype', ['object', 'string', 'category'])
@pytest.mark.parametrize('title,values,positions', [
    ('Possibly mixed numeric values', ['1', '2', '3', '4', 'bad', None], [5]),
    ('Equivalent category labels', ['A', 'a', 'b', 'c', None], [1, 2]),
    ('Surrounding whitespace', [' a', 'b', None], [1]),
])
def test_badge_matches_exact_evidence_with_missing_and_duplicate_indices(dtype, title, values, positions):
    frame = pd.DataFrame({'label': pd.Series(values, dtype=dtype)})
    frame.index = ['same'] * len(frame)
    original = frame.copy(deep=True)
    issue = next(i for i in analyze(frame) if i.title == title)
    detail = inspect_finding(frame, issue)
    assert issue.count == detail['affected_count'] == len(positions)
    assert detail['preview']['positions'] == positions
    pd.testing.assert_frame_equal(frame, original)
