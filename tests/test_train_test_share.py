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


@pytest.mark.parametrize('tune', [False, 'random'])
def test_stratified_holdout_uses_observed_categories(tune):
    labels = pd.Categorical(['A', 'B'] * 8, categories=['A', 'B', 'unused'])
    frame = pd.DataFrame({'x': range(16), 'target': labels})
    result = train(frame, 'target', 'Decision Tree', test_size=.25, tune=tune)
    assert result.metadata['test_rows'] == 4
    assert result.metrics['Class labels'] == ['A', 'B']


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


def test_polynomial_regression_fits_quadratic_terms_on_the_shared_holdout():
    import numpy as np

    x = np.linspace(-5, 5, 80)
    frame = pd.DataFrame({'x': x, 'target': 2 + 3 * x + 4 * x**2})
    linear, polynomial = compare(frame, 'target', ['Linear Regression', 'Polynomial Regression'])
    assert linear.metadata['test_positions'] == polynomial.metadata['test_positions']
    assert linear.metrics['RMSE'] > 1
    assert polynomial.metrics['RMSE'] < 1e-10
    assert polynomial.metadata['fitted_preparation']['output_features'] == 2
    wide = pd.DataFrame({f'x{i}': x + i for i in range(50)})
    wide['target'] = frame['target']
    with pytest.raises(ValueError, match='Quadratic terms exceed'):
        train(wide, 'target', 'Polynomial Regression')


@pytest.mark.parametrize('algorithm,message', [
    ('Poisson Regression', 'nonnegative target'),
    ('Gamma Regression', 'strictly positive target'),
])
def test_specialized_regression_requires_a_suitable_target(algorithm, message):
    frame = pd.DataFrame({'x': range(20), 'target': range(-10, 10)})
    with pytest.raises(ValueError, match=message):
        train(frame, 'target', algorithm)
