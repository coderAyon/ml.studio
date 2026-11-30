"""Bounded, human-editable estimator settings and a small training-only search."""
import numpy as np


_ITERATIVE_DEFAULTS = {
    'SGD Classifier': {'loss': 'log_loss', 'max_iter': 1000},
    'SGD Regressor': {'max_iter': 1000},
    'Neural Network': {'hidden_layer_sizes': 32, 'max_iter': 400},
    'Neural Network Regressor': {'hidden_layer_sizes': 32, 'max_iter': 400},
}

# These options keep resource use bounded and model manifests JSON-compatible.
_REGRESSION_DEFAULTS = {
    'Huber Regression': {'max_iter': 500},
    'Linear SVR': {'max_iter': 5000},
    'RANSAC Regression': {'max_skips': 1_000_000, 'stop_n_inliers': 1_000_000, 'stop_score': 1_000_000.0},
    'Theil-Sen Regression': {'max_subpopulation': 300},
    'Kernel Ridge': {'kernel': 'rbf'},
    'Gaussian Process Regressor': {'alpha': .0001, 'normalize_y': True},
}

# Defaults for the editable fields in the locked scikit-learn release.
# Keep these available to the workspace before any estimator is imported.
_FOREST = {'max_depth': None, 'n_estimators': 100, 'min_samples_split': 2, 'min_samples_leaf': 1}
_BOOSTING = {'max_depth': 3, 'n_estimators': 100}
_EDITABLE_DEFAULTS = {
    'Logistic Regression': {'C': 1.0, 'l1_ratio': 0.0},
    'Random Forest': _FOREST,
    'Random Forest Regressor': _FOREST,
    'Decision Tree': {'max_depth': None},
    'Decision Tree Regressor': {'max_depth': None},
    'KNN': {'n_neighbors': 5},
    'KNN Regressor': {'n_neighbors': 5},
    'SVM': {'C': 1.0},
    'SVR': {'C': 1.0},
    'Linear SVM': {'C': 1.0},
    'Ridge': {'alpha': 1.0},
    'Lasso': {'alpha': 1.0},
    'Elastic Net': {'alpha': 1.0, 'l1_ratio': 0.5},
    'Extra Trees': {'max_depth': None, 'n_estimators': 100},
    'Extra Trees Regressor': {'max_depth': None, 'n_estimators': 100},
    'Gradient Boosting': _BOOSTING,
    'Gradient Boosting Regressor': {**_BOOSTING, 'alpha': 0.9},
    'AdaBoost': {'n_estimators': 50},
    'AdaBoost Regressor': {'n_estimators': 50},
    'Huber Regression': {'alpha': .0001, 'epsilon': 1.35},
    'RANSAC Regression': {'max_trials': 100},
    'Quantile Regression': {'alpha': 1.0, 'quantile': .5},
    'Poisson Regression': {'alpha': 1.0},
    'Gamma Regression': {'alpha': 1.0},
    'Linear SVR': {'C': 1.0},
    'Kernel Ridge': {'alpha': 1.0},
    'Bagging Regressor': {'n_estimators': 10},
    'Histogram Gradient Boosting Regressor': {'max_depth': None, 'learning_rate': .1},
    **{name: {'alpha': 0.0001} for name in _ITERATIVE_DEFAULTS},
}


def parameter_specs(algorithm):
    from .training import ALGORITHMS
    if algorithm not in ALGORITHMS:
        raise KeyError(algorithm)
    defaults = _EDITABLE_DEFAULTS.get(algorithm, {})
    spec = {}
    for key,low,high in [('n_neighbors',1,99),('max_depth',1,50),('n_estimators',10,200),('C',.001,1000),('alpha',.0001,100),('l1_ratio',0,1)]:
        if key in defaults:spec[key]={'default':defaults[key],'min':low,'max':high,'integer':key in {'n_neighbors','max_depth','n_estimators'}}
    for key, label, low, high in [
        ('epsilon', 'Outlier threshold (epsilon)', 1.01, 10),
        ('quantile', 'Target quantile', .01, .99),
        ('max_trials', 'Maximum trials', 1, 200),
        ('learning_rate', 'Learning rate', .001, 1),
    ]:
        if key in defaults:
            spec[key] = {'label': label, 'default': defaults[key], 'min': low, 'max': high, 'integer': key == 'max_trials'}
    if algorithm in _ITERATIVE_DEFAULTS:
        settings = _ITERATIVE_DEFAULTS[algorithm]
        spec['max_iter'] = {'label': 'Maximum iterations', 'default': settings['max_iter'], 'min': 1, 'max': 2000, 'integer': True}
        if 'hidden_layer_sizes' in settings:
            spec['hidden_layer_sizes'] = {'label': 'Units in the hidden layer', 'default': settings['hidden_layer_sizes'], 'min': 1, 'max': 256, 'integer': True}
    if algorithm in {"Random Forest", "Random Forest Regressor"}:
        for key, label, lower in [("min_samples_split","Minimum samples to split",2),
                                  ("min_samples_leaf","Minimum samples per leaf",1)]:
            spec[key] = {"label":label, "default":defaults[key], "min":lower, "max":100, "integer":True}
    return spec


def model_parameters(algorithm,values=None):
    values={} if values is None else values;spec=parameter_specs(algorithm)
    if not isinstance(values,dict) or set(values)-set(spec):raise ValueError('Unsupported model parameter. Review model settings.')
    for key,v in values.items():
        s=spec[key]
        if v is None and key=='max_depth':continue
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not s['min']<=v<=s['max'] or (s['integer'] and type(v) is not int):
            raise ValueError(f'{key} must be {"an integer" if s["integer"] else "a number"} from {s["min"]} to {s["max"]}.')
    return {**_ITERATIVE_DEFAULTS.get(algorithm, {}), **_REGRESSION_DEFAULTS.get(algorithm, {}), **values}


def search_grid(algorithm,min_rows):
    specs=parameter_specs(algorithm)
    for key,values in [('n_neighbors',[1,3,5]),('C',[.1,1.,10.]),('alpha',[.01,.1,1.]),('max_depth',[3,6,None]),('n_estimators',[30,60,100])]:
        if key in specs:
            candidates=[v for v in values if key!='n_neighbors' or v<=min_rows]
            if len(candidates)<2:raise ValueError('Too few training rows for neighbor search. Add rows or turn off tuning.')
            return {'model__'+key:candidates}
    raise ValueError('Small parameter search is unavailable for this method. Choose editable settings or another method.')


def search_distribution(grid):
    from scipy.stats import loguniform, randint
    key, values = next(iter(grid.items()))
    parameter = key.removeprefix("model__")
    if parameter in {"C", "alpha"}:
        return {key: loguniform(min(values), max(values))}
    if parameter in {"n_neighbors", "n_estimators"}:
        return {key: randint(min(values),max(values)+1)}
    return {key: [2, 3, 4, 6, 8, None]}


def searchable_algorithms():
    from .training import ALGORITHMS
    return [name for name in ALGORITHMS
            if set(parameter_specs(name)) & {"n_neighbors", "C", "alpha", "max_depth", "n_estimators"}]
