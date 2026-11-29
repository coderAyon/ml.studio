import pandas as pd
import pytest
from mlstudio.training import train,compare


def test_train_and_comparison_respect_same_selected_test_share():
    frame=pd.DataFrame({'x':range(100),'category':['A','B']*50,'target':[0,1]*50})
    result=train(frame,'target','Decision Tree',test_size=.2)
    assert result.metadata['training_rows']==80 and result.metadata['test_rows']==20
    assert result.metadata['test_size']==.2
    results=compare(frame,'target',['Decision Tree','Logistic Regression'],test_size=.3)
    assert all(r.metadata['training_rows']==70 and r.metadata['test_rows']==30 for r in results)
    for size in [True,0.,.8,float('nan')]:
        with pytest.raises(ValueError,match='test share'):train(frame,'target','Decision Tree',test_size=size)


@pytest.mark.parametrize('protocol,column', [('group', 'entity'), ('time', 'timestamp')])
def test_saved_holdout_design_separates_groups_or_timestamps_and_roundtrips(tmp_path, protocol, column):
    from mlstudio.model_io import load_model, save_model

    frame = pd.DataFrame({
        'x': range(120), 'target': [0, 1] * 60,
        'entity': [f'entity-{n // 12}' for n in range(120)],
        'timestamp': pd.date_range('2025-01-01', periods=12).repeat(10),
    }).sample(frac=1, random_state=31).reset_index(drop=True)
    validation = {'protocol': protocol, 'column': column}
    first, second = compare(frame, 'target', ['Decision Tree', 'Logistic Regression'],
                            test_size=.25, validation=validation)
    test = first.metadata['test_positions']
    development = frame.drop(index=test)[column]
    assert first.metadata['validation'] == validation
    assert test == second.metadata['test_positions']
    assert column not in first.metadata['features']
    assert set(development).isdisjoint(frame.iloc[test][column])
    if protocol == 'time':
        assert development.max() < frame.iloc[test][column].min()
    path = tmp_path / 'design.mlmodel'
    save_model(path, first)
    assert load_model(path).metadata['test_positions'] == test

    tuned = train(frame, 'target', 'Decision Tree', test_size=.25, validation=validation, tune='random')
    assert tuned.metadata['test_positions'] == test
    assert tuned.metadata['tuning']['folds'] == 3


def test_exploratory_metadata_records_pre_split_cleaning():
    frame = pd.DataFrame({'x': range(40), 'target': [0, 1] * 20})
    result = train(frame, 'target', 'Decision Tree', exploratory_cleaning=True)
    assert result.metadata['exploratory_cleaning'] is True
