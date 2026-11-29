"""Real SQLite operations must commit/rollback and release every connection."""
import gc
import json
import warnings

import pytest
from mlstudio.storage import Store


def test_history_connections_close_on_reads_writes_and_failed_serialization(tmp_path):
    gc.collect()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', ResourceWarning)
        store = Store(tmp_path)
        store.add('Decision Tree', {'accuracy': .75})
        store.record_final_exposure('dataset-a', 'split-a')
        assert store.final_exposure_count('dataset-a') == 1
        assert store.final_exposure_count('dataset-b') == 0
        assert json.loads(store.history()[0][2]) == {'accuracy': .75}
        with pytest.raises(ValueError): store.add('invalid', {'score': float('nan')})
        assert len(Store(tmp_path).history()) == 1
        gc.collect()
    assert not [warning for warning in captured if 'unclosed database' in str(warning.message)]


def test_saved_history_can_delete_one_run_by_stable_id(tmp_path):
    store = Store(tmp_path)
    store.add('KNN', {'accuracy': .8})
    store.add('Random Forest', {'accuracy': .9})

    history = store.history_with_ids()
    assert [entry['algorithm'] for entry in history] == ['Random Forest', 'KNN']
    removed_id = history[0]['id']

    assert store.delete_experiment(removed_id) is True
    assert store.delete_experiment(removed_id) is False
    remaining = store.history_with_ids()
    assert len(remaining) == 1
    assert remaining[0]['algorithm'] == 'KNN'
    assert json.loads(remaining[0]['result']) == {'accuracy': .8}
    # Keep the legacy history API used by the Qt shell intact.
    assert store.history()[0][1] == 'KNN'


def test_holdout_predictions_survive_reopening_and_follow_run_deletion(tmp_path):
    store = Store(tmp_path)
    old_run = store.add('Linear Regression', {'metrics': {'RMSE': .2}})
    evidence = [[3, 4.0, 3.8], [7, 0.0, .2]]
    new_run = store.add('Linear Regression', {'metrics': {'RMSE': .2}}, evidence)
    reopened = Store(tmp_path)
    assert reopened.holdout_predictions(old_run) is None
    assert reopened.holdout_predictions(new_run) == evidence
    assert json.loads(reopened.history()[0][2]) == {'metrics': {'RMSE': .2}}

    with pytest.raises(ValueError):
        reopened.add('Invalid', {}, [[1, 1., float('nan')]])
    assert len(reopened.history()) == 2
    assert reopened.delete_experiment(new_run)
    assert reopened.holdout_predictions(new_run) is None
