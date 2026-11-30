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


def test_saved_models_register_rename_and_cleanup(tmp_path):
    store = Store(tmp_path)
    exp_id = store.add('KNN', {'metrics': {'Accuracy': 0.9}, 'metadata': {'target': 'label'}})
    managed_dir = tmp_path / 'saved_models'
    managed_dir.mkdir()
    auto_file = managed_dir / f'run-{exp_id}.mlmodel'
    auto_file.write_bytes(b'auto-bundle')
    external_file = tmp_path / 'exported.mlmodel'
    external_file.write_bytes(b'external-bundle')

    auto_id = store.register_saved_model(
        name='KNN', algorithm='KNN', target='label', task='classification',
        primary_metric='Accuracy', primary_score=0.9, path=auto_file,
        source_kind='auto', experiment_id=exp_id,
    )
    ext_id = store.register_saved_model(
        name='External KNN', algorithm='KNN', target='label', task='classification',
        primary_metric='Accuracy', primary_score=0.9, path=external_file,
        source_kind='file', experiment_id=exp_id,
    )

    store.update_saved_model_name(auto_id, 'Iris Classifier')
    entries = store.saved_models()
    assert [e['id'] for e in entries] == [ext_id, auto_id]
    assert entries[1]['name'] == 'Iris Classifier'
    assert all(e['available'] for e in entries)

    assert store.delete_saved_model(auto_id) is True
    assert not auto_file.exists()
    assert store.delete_saved_model(ext_id) is True
    assert external_file.exists()
