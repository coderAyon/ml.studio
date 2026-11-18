import json
import pandas as pd
from mlstudio.preprocessing import preview_change


def test_receipt_detects_tradeoff_without_mutating_source():
    f = pd.DataFrame({'label': ['A', 'a', 'B']}, index=[7, 7, 7])
    original = f.copy(deep=True)
    p = preview_change(f, 'Lowercase labels', 'label')
    r = p['receipt']
    assert r['additional_duplicates'] == 1
    assert r['column_evidence'][0]['distinct_after'] == 2
    assert len(r['warnings']) == 2
    assert r['status'] == 'preview_only'
    json.dumps(r, allow_nan=False)
    pd.testing.assert_frame_equal(f, original)


def test_removal_is_not_mistaken_for_imputation():
    p = preview_change(pd.DataFrame({'x': [1., None, 3.]}), 'Drop missing rows', 'x')
    r = p['receipt']
    assert r['missing_cells_delta'] == -1
    assert r['removed_rows'] == 1
    assert r['rows_retained_percent'] == 66.67
    assert any('discarded' in w for w in r['warnings'])


def test_whole_data_imputation_receipt_requires_fold_fit():
    r = preview_change(pd.DataFrame({'x': [1., None, 3.]}), 'Fill missing', 'x')['receipt']
    assert r['requires_training_fold_fit']
    assert r['removed_rows'] == 0
    assert r['missing_cells_delta'] == -1


def test_deduplication_reports_signed_improvement():
    r = preview_change(pd.DataFrame({'x': [1, 1, 2]}), 'Remove duplicates')['receipt']
    assert r['duplicate_rows_delta'] == -1
    assert r['additional_duplicates'] == 0
    assert r['column_evidence'] == []


def test_renaming_the_outcome_preserves_its_distribution():
    frame = pd.DataFrame({'outcome': ['A', 'A', 'B']})
    receipt = preview_change(frame, 'Rename column', 'outcome', 'result', target='outcome')['receipt']
    shift = receipt['target_shift']
    assert shift['status'] == 'ready'
    assert shift['after_target'] == 'result'
    assert shift['max_share_change_pp'] == 0
    assert shift['removed_classes'] == []
