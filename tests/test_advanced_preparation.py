import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from mlstudio.training import train,predict,ALGORITHMS,REGRESSION


def frame():
    f=pd.DataFrame({'x':np.arange(80,dtype=float),'z':np.sin(np.arange(80)),
                    'constant':np.ones(80),'kind':['a','b',None,'a']*20,'target':[0,1]*40})
    f.loc[[2,5,9,30],'x']=np.nan
    return f


@pytest.mark.parametrize("algorithm,regression", [
    ("SGD Classifier", False), ("SGD Regressor", True),
    ("Neural Network", False), ("Neural Network Regressor", True),
])
def test_iterative_learners_fit_and_reopen(tmp_path, algorithm, regression):
    from mlstudio.flow_engine import CATALOG
    from mlstudio.model_io import save_model, load_model
    from mlstudio.model_settings import parameter_specs, model_parameters
    from sklearn.datasets import load_diabetes, load_iris

    data = (load_diabetes if regression else load_iris)(as_frame=True).frame
    settings = {"max_iter": 350}
    if algorithm.startswith("Neural Network"):
        settings["hidden_layer_sizes"] = 12
    assert (algorithm in REGRESSION) == regression
    assert algorithm in {kind for kind, *_ in CATALOG}
    assert parameter_specs(algorithm)["max_iter"]["integer"]
    with pytest.raises(ValueError):
        model_parameters(algorithm, {"max_iter": -1})
    fitted = train(data, "target", algorithm, seed=19, parameters=settings)
    assert np.isfinite(fitted.metrics["RMSE" if regression else "Accuracy"])
    assert fitted.metadata["parameters"]["random_state"] == 19
    assert len(fitted.metadata["test_positions"]) == fitted.metadata["test_rows"]
    path = tmp_path / "learner.mlstudio"
    save_model(path, fitted)
    restored = load_model(path)
    inputs = data.drop(columns="target").iloc[:6]
    np.testing.assert_allclose(predict(restored, inputs), predict(fitted, inputs))


@pytest.mark.parametrize("methods", [
    ["SGD Classifier", "Neural Network"], ["SGD Regressor", "Neural Network Regressor"],
])
def test_iterative_learners_compare_on_identical_rows(methods):
    from mlstudio.training import compare
    records = frame()
    if methods[0] in REGRESSION:
        records["target"] = records["z"] * .4
    first, second = compare(records, "target", methods, seed=29)
    assert [first.metadata["algorithm"], second.metadata["algorithm"]] == methods
    assert first.metadata["test_positions"] == second.metadata["test_positions"]


@pytest.mark.parametrize("scaling", ["quantile_uniform", "quantile_normal"])
def test_distribution_and_rare_category_filters_fit_training_only_and_reopen(tmp_path, scaling):
    from mlstudio.model_io import save_model, load_model

    f = frame()
    training, holdout = train_test_split(f.index, random_state=42, test_size=.25, stratify=f.target)
    f["kind"] = "common"
    f.loc[training[:2], "kind"] = "rare"
    f.loc[holdout, ["x", "kind"]] = [100000., "future"]
    plan = {"scaling": scaling, "category_min_count": 3}
    result = train(f, "target", "Decision Tree", preparation=plan)
    pre = result.pipeline.named_steps["preprocess"].named_transformers_
    transform = pre["numeric"].named_steps["scaler"]
    assert transform.quantiles_[-1, 0] == f.loc[training, "x"].max()
    enc = pre["categorical"].named_steps["encoder"]
    assert list(enc.infrequent_categories_[0]) == ["rare"]
    assert "future" not in enc.categories_[0]
    encoded = pre["categorical"].transform(pd.DataFrame({"kind": ["rare", "future", "common"]}))
    np.testing.assert_array_equal(encoded[0], encoded[1])
    assert not np.array_equal(encoded[1], encoded[2])
    path = tmp_path / "model.mlstudio"
    save_model(path, result)
    reopened = load_model(path)
    future = f.drop(columns="target").loc[holdout]
    assert reopened.metadata["preparation"]["category_min_count"] == 3
    np.testing.assert_array_equal(predict(reopened, future), predict(result, future))


@pytest.mark.parametrize("threshold", [0, True, 1.5, "3"])
def test_rare_category_minimum_is_a_positive_integer(threshold):
    from mlstudio.training_prep import validate_preparation
    with pytest.raises(ValueError, match="category_min_count"):
        validate_preparation({"category_min_count": threshold})


@pytest.mark.parametrize('imputation',['median','mean','most_frequent','constant','knn'])
def test_fill_strategies_missing_categories_and_prediction(imputation):
    f=frame();original=f.copy(deep=True)
    result=train(f,'target','Decision Tree',preparation={'imputation':imputation,'constant_value':-7,
        'categorical_imputation':'constant','categorical_constant':'Unknown','missing_indicators':True})
    values=result.pipeline[:-1].transform(f.drop(columns='target'))
    assert np.isfinite(values).all()
    assert result.metadata['fitted_preparation']['output_features']==values.shape[1]
    assert any('missingindicator' in name for name in result.metadata['fitted_preparation']['encoded_columns'])
    assert any('Unknown' in name for name in result.metadata['fitted_preparation']['encoded_columns'])
    assert len(predict(result,f.drop(columns='target').head()))==5
    pd.testing.assert_frame_equal(f,original)
    imputer=result.pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['imputer']
    if imputation=='constant':assert imputer.statistics_[0]==-7
    if imputation=='knn':assert len(imputer._fit_X)==60


@pytest.mark.parametrize('scaling',['standard','robust','minmax','minmax_symmetric','center','maxabs','l1','l2','none'])
def test_scalers_fit_train_and_transform_future(scaling):
    f=frame();result=train(f,'target','Decision Tree',preparation={'scaling':scaling})
    numeric=result.pipeline.named_steps['preprocess'].named_transformers_['numeric']
    future=np.array([[10000.,.5,1.]])
    values=numeric.transform(future)
    assert np.isfinite(values).all()
    if scaling=='minmax':
        xt,_,_,_=train_test_split(f.drop(columns='target'),f.target,random_state=42,test_size=.25,stratify=f.target)
        assert numeric.named_steps['scaler'].data_max_[0]==xt.x.max()
        assert values[0,0]>1  # Do not silently clip unseen values.
    if scaling=='minmax_symmetric':
        scaler=numeric.named_steps['scaler']
        np.testing.assert_allclose(scaler.transform([scaler.data_min_])[0],[-1,-1,-1])
        assert values[0,0]>1
    if scaling=='center':
        scaler=numeric.named_steps['scaler']
        np.testing.assert_allclose(scaler.transform([scaler.mean_])[0],[0,0,0])
        assert scaler.scale_ is None
    if scaling in {'l1','l2'}:
        np.testing.assert_allclose(np.linalg.norm(values,ord=1 if scaling=='l1' else 2,axis=1),1)


@pytest.mark.parametrize('reduction',['f_test','pca'])
@pytest.mark.parametrize('bins',['uniform','quantile'])
def test_binning_and_reduction_are_fitted_and_predictable(reduction,bins):
    f=frame();result=train(f,'target','Logistic Regression',preparation={'discretization':bins,
        'bins':3,'remove_constant':True,'feature_selection':reduction,'selection_k':2,'pca_components':2})
    assert result.metadata['fitted_preparation']['output_features']==2
    assert len(predict(result,f.drop(columns='target').head()))==5
    pre=result.pipeline.named_steps['preprocess'].named_transformers_['numeric']
    xt,_,_,_=train_test_split(f.drop(columns='target'),f.target,random_state=42,test_size=.25,stratify=f.target)
    assert pre.named_steps['discretizer'].bin_edges_[0][-1]==xt.x.max()


def test_knn_budget_and_pca_errors_are_actionable():
    with pytest.raises(ValueError,match='2,000'):train(pd.concat([frame()]*26,ignore_index=True),'target','Decision Tree',preparation={'imputation':'knn'})
    with pytest.raises(ValueError,match='PCA'):train(frame(),'target','Decision Tree',preparation={'feature_selection':'pca','pca_components':50})


def test_disabling_imputation_preserves_missing_values_and_training_explains_requirement():
    f=frame()
    from mlstudio.training_prep import validate_preparation
    plan=validate_preparation({'imputation':'none','categorical_imputation':'none','scaling':'none'})
    assert plan['imputation']=='none' and plan['scaling']=='none'
    with pytest.raises(ValueError,match='enable Impute missing values'):
        train(f,'target','Decision Tree',preparation=plan)


@pytest.mark.parametrize('algorithm',list(ALGORITHMS))
def test_every_registered_algorithm_can_train_and_predict(algorithm):
    f=frame()
    if algorithm in REGRESSION:f['target']=2+np.arange(80)*.3+np.cos(np.arange(80))
    result=train(f,'target',algorithm)
    assert len(predict(result,f.drop(columns='target').head()))==5
    assert result.metadata['training_rows']==60 and result.metadata['test_rows']==20
def test_per_column_encoding_and_text_vocabulary_fit_only_on_training_and_reopen(tmp_path):
    from mlstudio.model_io import load_model, save_model

    frame = pd.DataFrame({
        'description': ['alpha document', 'beta document'] * 48 + ['reservedword document'] * 24,
        'rank': ['first', 'second'] * 60,
        'channel': ['web', 'store', 'other'] * 40,
        'date': pd.date_range('2026-01-01', periods=120).astype(str),
        'label': ['A', 'B'] * 60,
    })
    plan = {'categorical_encodings': {'description': 'tfidf', 'rank': 'ordinal', 'channel': 'drop_first'},
            'text_max_features': 30}
    model = train(frame, 'label', 'Decision Tree', test_size=.2, preparation=plan,
                  validation={'protocol': 'time', 'column': 'date'})
    fitted = model.pipeline.named_steps['preprocess']
    vectorizer = fitted.named_transformers_['text_0'].vectorizer_
    assert 'reservedword' not in vectorizer.vocabulary_
    assert 'alpha' in vectorizer.vocabulary_
    assert model.metadata['fitted_preparation']['text_features'][0]['column'] == 'description'
    incoming = pd.DataFrame({'rank': ['unseen', 'first'], 'description': ['reservedword', None],
                             'channel': ['unseen', 'store']})
    assert not np.any(fitted.named_transformers_['text_0'].transform(incoming[['description']]))
    assert fitted.named_transformers_['categorical'].transform(incoming[['rank', 'channel']])[0, 0] == -1
    assert fitted.named_transformers_['categorical'].transform(incoming[['rank', 'channel']]).shape[1] == 3
    destination = tmp_path / 'mixed-encoding.mlmodel'
    save_model(destination, model)
    assert predict(load_model(destination), incoming).tolist() == predict(model, incoming).tolist()


def test_training_category_encoding_rejects_invalid_plans_and_numeric_columns():
    from mlstudio.training import build_pipeline
    from mlstudio.training_prep import validate_preparation

    with pytest.raises(ValueError, match='encoding'):
        validate_preparation({'categorical_encodings': {'name': 'invented'}})
    with pytest.raises(ValueError, match='text_max_features'):
        validate_preparation({'text_max_features': 501})
    with pytest.raises(ValueError, match='text or category'):
        build_pipeline(pd.DataFrame({'amount': range(20)}), 'Decision Tree',
                       {'categorical_encodings': {'amount': 'tfidf'}})


def test_column_encoding_preserves_distinct_names_when_labels_contain_underscores():
    from mlstudio.training import fit_workflow_model

    frame = pd.DataFrame({'a': ['b_x', 'c'] * 12, 'a_b': ['x', 'y'] * 12,
                          'rank': ['first', 'second'] * 12, 'label': [0, 1] * 12})
    result = fit_workflow_model(frame, 'label', 'Decision Tree',
                               {'categorical_encodings': {'rank': 'ordinal'}})
    names = result.metadata['fitted_preparation']['encoded_columns']
    assert len(names) == len(set(names)) == 5
