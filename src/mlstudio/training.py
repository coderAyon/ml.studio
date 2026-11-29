"""Training-only preprocessing and deterministic holdout evaluation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING
import time
import hashlib
import numpy as np
import pandas as pd
from .jobs import checkpoint

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


TRAINING_LIMITS = {'min_rows': 8, 'max_rows': 20_000, 'max_inputs': 200}

# Display order and task metadata are available without importing scikit-learn.
_ESTIMATORS = {
    "Logistic Regression": ("linear_model", "LogisticRegression"),
    "Random Forest": ("ensemble", "RandomForestClassifier"),
    "Decision Tree": ("tree", "DecisionTreeClassifier"),
    "KNN": ("neighbors", "KNeighborsClassifier"),
    "SVM": ("svm", "SVC"),
    "Naive Bayes": ("naive_bayes", "GaussianNB"),
    "Linear Regression": ("linear_model", "LinearRegression"),
    "Ridge": ("linear_model", "Ridge"),
    "Random Forest Regressor": ("ensemble", "RandomForestRegressor"),
    "Decision Tree Regressor": ("tree", "DecisionTreeRegressor"),
    "SVR": ("svm", "SVR"),
    "Extra Trees": ("ensemble", "ExtraTreesClassifier"),
    "Gradient Boosting": ("ensemble", "GradientBoostingClassifier"),
    "AdaBoost": ("ensemble", "AdaBoostClassifier"),
    "Baseline classifier": ("dummy", "DummyClassifier"),
    "Extra Trees Regressor": ("ensemble", "ExtraTreesRegressor"),
    "Gradient Boosting Regressor": ("ensemble", "GradientBoostingRegressor"),
    "AdaBoost Regressor": ("ensemble", "AdaBoostRegressor"),
    "KNN Regressor": ("neighbors", "KNeighborsRegressor"),
    "Lasso": ("linear_model", "Lasso"),
    "Elastic Net": ("linear_model", "ElasticNet"),
    "Baseline Regressor": ("dummy", "DummyRegressor"),
    "SGD Classifier": ("linear_model", "SGDClassifier"),
    "SGD Regressor": ("linear_model", "SGDRegressor"),
    "Neural Network": ("neural_network", "MLPClassifier"),
    "Neural Network Regressor": ("neural_network", "MLPRegressor"),
    "Linear SVM": ("svm", "LinearSVC"),
}
REGRESSION = {name for name, (_, estimator) in _ESTIMATORS.items()
              if estimator.endswith("Regressor") or estimator in {"LinearRegression", "Ridge", "SVR", "Lasso", "ElasticNet"}}


@cache
def _estimator_modules():
    from sklearn import dummy, ensemble, linear_model, naive_bayes, neighbors, neural_network, svm, tree
    return {module.__name__.rsplit('.', 1)[-1]: module
            for module in (dummy, ensemble, linear_model, naive_bayes, neighbors, neural_network, svm, tree)}


class AlgorithmCatalog(Mapping):
    def __iter__(self):
        return iter(_ESTIMATORS)

    def __len__(self):
        return len(_ESTIMATORS)

    def __contains__(self, name):
        return name in _ESTIMATORS

    def __getitem__(self, name):
        module, estimator = _ESTIMATORS[name]
        return getattr(_estimator_modules()[module], estimator)


ALGORITHMS = AlgorithmCatalog()


@dataclass
class TrainingResult:
    pipeline: Pipeline
    metrics: dict
    metadata: dict
    workflow_source_hashes: frozenset[int] | None = None
    holdout_predictions: list | None = None


@dataclass
class FittedWorkflowModel:
    pipeline: Pipeline
    metadata: dict
    workflow_source_hashes: frozenset[int] | None = None


def build_pipeline(x,algorithm,preparation=None,seed=42,parameters=None):
    from .training_prep import (validate_preparation, numeric_pipeline, BoundedFeatureSelector,
                               FoldTextVectorizer, MAX_CATEGORY_LEVELS, RANKING_METHODS)
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
    from .model_settings import model_parameters
    p=validate_preparation(preparation);numeric=list(x.select_dtypes(include='number').columns)
    categorical=[c for c in x if c not in numeric]
    modes = p['categorical_encodings']
    if any(modes.get(column, 'one_hot') != 'one_hot' for column in numeric):
        raise ValueError('Use the selected encoding on a text or category column.')
    text_columns = [column for column in categorical if modes.get(column) == 'tfidf']
    categorical = [column for column in categorical if column not in text_columns]
    if p['imputation']=='knn' and (len(x)>2000 or len(numeric)>50):
        raise ValueError('KNN filling supports at most 2,000 rows and 50 numeric inputs. Choose median filling or a smaller extract.')
    threshold = p['category_min_count']
    frequency = threshold if threshold > 1 else None
    one_hot = dict(min_frequency=frequency, handle_unknown='infrequent_if_exist' if frequency else 'ignore',
                   sparse_output=False, max_categories=MAX_CATEGORY_LEVELS)
    encoder = OneHotEncoder(**one_hot)
    if any(modes.get(column, 'one_hot') != 'one_hot' for column in categorical):
        estimators = []
        for index, column in enumerate(categorical):
            mode = modes.get(column, 'one_hot')
            if mode == 'ordinal':
                item = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, encoded_missing_value=-2,
                                      min_frequency=frequency, max_categories=MAX_CATEGORY_LEVELS)
            else:
                item = OneHotEncoder(drop='first' if mode == 'drop_first' else None, **one_hot)
            estimators.append((f'column_{index}', item, [index]))
        encoder = ColumnTransformer(estimators)
    pre=ColumnTransformer([
        ('numeric',numeric_pipeline(p, len(x), seed),numeric),
        ('categorical',Pipeline([('imputer',SimpleImputer(strategy=p['categorical_imputation'],fill_value=p['categorical_constant'],keep_empty_features=True) if p['categorical_imputation']!='none' else 'passthrough'),
            ('encoder',encoder)]),categorical),
        *((f'text_{index}', FoldTextVectorizer(p['text_max_features']), [column])
          for index, column in enumerate(text_columns)),
    ])
    model=ALGORITHMS[algorithm](**model_parameters(algorithm,parameters))
    if 'random_state' in model.get_params():model.set_params(random_state=seed)
    if isinstance(model,(KNeighborsClassifier,KNeighborsRegressor)) and model.n_neighbors>len(x):
        raise ValueError(f'KNN needs at least {model.n_neighbors} training rows for {model.n_neighbors} neighbors. This split/fold has {len(x)}; reduce neighbors in model settings or use more training rows.')
    steps=[('preprocess',pre)]
    if p['remove_constant']:
        from sklearn.feature_selection import VarianceThreshold
        steps.append(('remove_constant',VarianceThreshold()))
    if p['feature_selection'] in RANKING_METHODS:
        steps.append(('feature_selection',BoundedFeatureSelector(p['selection_k'],algorithm in REGRESSION,p['feature_selection'],seed)))
    if p['feature_selection']=='pca':
        if p['pca_components']>len(x):raise ValueError('PCA components cannot exceed training rows. Reduce components in Prepare data.')
        steps.append(('pca',PCA(n_components=p['pca_components'],svd_solver='full')))
    elif p['feature_selection']=='svd':
        from sklearn.decomposition import TruncatedSVD
        steps.append(('projection', TruncatedSVD(n_components=p['pca_components'],random_state=seed)))
    elif p['feature_selection']=='random_projection':
        from sklearn.random_projection import GaussianRandomProjection
        steps.append(('projection', GaussianRandomProjection(n_components=p['pca_components'],random_state=seed)))
    return Pipeline([*steps,('model',model)])


def _training_inputs(frame, target, algorithm, preparation, design, test_size=None):
    from .training_prep import validate_preparation

    preparation=validate_preparation(preparation,frame.columns,target)
    if target not in frame or algorithm not in ALGORITHMS:
        raise ValueError("Select a valid target and algorithm.")
    if not frame.columns.is_unique:raise ValueError('Resolve duplicate input column names before training.')
    minimum = TRAINING_LIMITS['min_rows'] if test_size is not None else 2
    if not minimum <= len(frame) <= TRAINING_LIMITS['max_rows']:
        if test_size is None:
            raise ValueError('Fit model supports 2–20,000 input rows.')
        raise ValueError("Model Lab supports 8–20,000 rows. Import a suitable extract or filter rows in Preprocessing.")
    if frame[target].isna().any():
        raise ValueError("Target contains missing values. Review these rows before training.")
    column = design['column']
    if column:
        if column not in frame or column == target:
            raise ValueError('In Validation design, select a split column different from the outcome.')
        preparation['excluded'] = list(dict.fromkeys([*preparation['excluded'], column]))
    x, y = frame.drop(columns=[target,*preparation['excluded']]), frame[target]
    if len(x.columns)>TRAINING_LIMITS['max_inputs']:raise ValueError('Model Lab supports at most 200 retained input features. Exclude unused columns in Prepare data.')
    if not len(x.columns):
        raise ValueError("At least one feature is required.")
    regression = algorithm in REGRESSION
    if pd.api.types.is_numeric_dtype(y) and np.isinf(y.to_numpy(dtype=float,na_value=np.nan)).any():
        raise ValueError('The outcome contains infinite values. Review and correct it before training.')
    if regression:
        try:y = pd.to_numeric(y, errors="raise")
        except (ValueError,TypeError) as exc:raise ValueError('Regression needs a numeric outcome. Review nonnumeric labels or choose classification.') from exc
        if not np.isfinite(y.to_numpy(dtype=float)).all():raise ValueError("The outcome contains infinite values. Review and correct it before training.")
    elif y.nunique() < 2:
        raise ValueError("Classification requires at least two classes.")
    numeric = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x if c not in numeric]
    modes = preparation['categorical_encodings']
    non_text_categories = [c for c in categorical if modes.get(c) != 'tfidf']
    if preparation['imputation']=='none' and numeric and x[numeric].isna().any().any():
        raise ValueError('Numeric inputs still contain missing values. In the workflow Preprocess settings, enable Impute missing values or add a Missing values step.')
    if preparation['categorical_imputation']=='none' and non_text_categories and x[non_text_categories].isna().any().any():
        raise ValueError('Category inputs still contain missing values. In the workflow Preprocess settings, enable category imputation or add a Missing values step.')
    if preparation['imputation']=='knn' and (len(frame)>2000 or len(numeric)>50):
        raise ValueError('KNN filling supports up to 2,000 rows and 50 numeric inputs on this local engine. Use median filling or a smaller extract.')
    if numeric and np.isinf(x[numeric].to_numpy(dtype=float,na_value=np.nan)).any():
        raise ValueError("Features contain infinity. Preview 'Replace infinity with missing' in Dataset Explorer, then retry training.")
    from .training_prep import encoded_width_bound
    # Retain the guided trainer's existing conservative cardinality guard too.
    raw_width=len(numeric)+sum(x[c].nunique(dropna=False) for c in non_text_categories if modes.get(c) != 'ordinal')
    encoded_width=max(raw_width,encoded_width_bound(x,preparation))
    if len(x)*max(1,encoded_width)>5_000_000:
        raise ValueError("Too many encoded category values for the local memory budget. Exclude identifier/high-cardinality columns or use a smaller dataset.")
    if not regression:
        from sklearn.utils.multiclass import type_of_target
        try:target_type=type_of_target(y)
        except (ValueError,TypeError) as exc:raise ValueError('Outcome labels have mixed or unsupported types. Review them or convert the outcome to text in Prepare data.') from exc
        if target_type not in {'binary','multiclass'}:
            if target_type.startswith('continuous'):raise ValueError('This outcome contains continuous numbers. Choose Regression to predict a quantity.')
            raise ValueError('Classification needs discrete category labels. Review this outcome or convert its labels to text in Prepare data.')
        if test_size is not None and design['protocol'] == 'random':
            counts=y.value_counts()
            if counts.min()<2:raise ValueError("Each class needs at least two rows for a stratified split. Review rare classes or choose a suitable outcome.")
            if len(counts)>int(np.ceil(len(frame)*test_size)) or len(counts)>len(frame)-int(np.ceil(len(frame)*test_size)):
                raise ValueError("There are too many classes for this holdout split. Use more data or review the selected outcome.")
    # Conversion is stateless; learned statistics remain entirely inside the pipeline.
    x = x.copy()
    for c in categorical:
        x[c] = x[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return x, y, preparation, regression


def fit_workflow_model(frame, target, algorithm, preparation=None, parameters=None):
    """Fit every input row for a workflow that evaluates a separate table."""
    from .holdout import holdout_design
    from .training_prep import fitted_preparation_summary

    checkpoint()
    x, y, plan, _ = _training_inputs(frame, target, algorithm, preparation, holdout_design())
    pipeline = build_pipeline(x, algorithm, plan, parameters=parameters)
    pipeline.fit(x, y)
    checkpoint()
    metadata = {'algorithm': algorithm, 'target': target, 'features': list(x.columns),
                'training_rows': len(x), 'fitted_preparation': fitted_preparation_summary(pipeline)}
    return FittedWorkflowModel(pipeline, metadata)


def train(frame: pd.DataFrame, target: str, algorithm: str, seed: int = 42, test_size: float = .25, preparation=None,parameters=None,tune=False,exploratory_cleaning=False,validation=None) -> TrainingResult:
    checkpoint()
    if tune not in (True, False, "grid", "random"):
        raise ValueError("Choose no search, grid search, or randomized search.")
    if isinstance(test_size,bool) or not isinstance(test_size,(int,float)) or not np.isfinite(test_size) or not .1<=test_size<=.4:
        raise ValueError("Choose a test share between 10% and 40%.")
    from sklearn.linear_model import SGDClassifier, SGDRegressor
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, mean_absolute_error,
                                 mean_squared_error, precision_recall_fscore_support, r2_score, roc_auc_score)
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from .holdout import holdout_design, partition_holdout, tuning_splits
    from .training_prep import fitted_preparation_summary

    design = holdout_design(validation)
    x, y, preparation, regression = _training_inputs(frame, target, algorithm, preparation, design, test_size)
    train_positions, test_positions, split_values = partition_holdout(frame, target, y, regression, design, test_size, seed)
    x_train, x_test = x.iloc[train_positions], x.iloc[test_positions]
    y_train, y_test = y.iloc[train_positions], y.iloc[test_positions]
    pipeline=build_pipeline(x_train,algorithm,preparation,seed,parameters)
    tuning=None
    started = time.perf_counter()
    try:
        checkpoint()
        if tune:
            from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
            from sklearn.metrics import get_scorer
            from .model_settings import search_grid
            training_units = None if split_values is None else split_values[train_positions]
            splits = tuning_splits(x_train, y_train, regression, design, training_units, seed)
            grid=search_grid(algorithm,min(len(tr) for tr,_ in splits))
            score_candidate = get_scorer('neg_root_mean_squared_error' if regression else 'f1_macro')
            def score_fold(estimator, inputs, outcome):
                checkpoint()
                return score_candidate(estimator, inputs, outcome)
            search_options = {"cv": splits, "scoring": score_fold, "n_jobs": 1, "error_score": "raise"}
            if tune == "random":
                from .model_settings import search_distribution
                search = RandomizedSearchCV(pipeline, search_distribution(grid), n_iter=6,
                                            random_state=seed, **search_options)
            else:
                search = GridSearchCV(pipeline, grid, **search_options)
            search.fit(x_train,y_train);pipeline=search.best_estimator_
            tuning={'folds':3,'method':'Randomized search' if tune == "random" else 'Grid search',
                'scope':'Training rows only; holdout untouched during search','best_parameters':search.best_params_,
                'metric':'negative RMSE' if regression else 'Macro F1','candidates':[{'parameters':p,'mean_score':float(v)} for p,v in zip(search.cv_results_['params'],search.cv_results_['mean_test_score'])]}
        else:pipeline.fit(x_train, y_train)
    except ValueError as exc:
        if preparation['feature_selection']=='pca':raise ValueError(f'PCA could not fit. Choose components no larger than the remaining encoded input count. Details: {exc}') from exc
        if preparation['remove_constant'] and 'variance threshold' in str(exc):raise ValueError('All input features are constant in training rows. Keep constant features or choose other inputs.') from exc
        raise
    checkpoint()
    duration = time.perf_counter()-started
    model=pipeline.named_steps['model']
    pred = pipeline.predict(x_test)
    from .evaluation import class_coverage, holdout_details, scalar
    coverage = None
    if regression:
        metrics = {"MAE": mean_absolute_error(y_test, pred), "MSE": mean_squared_error(y_test, pred), "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))), "R2": r2_score(y_test, pred)}
        from sklearn.metrics import explained_variance_score, mean_absolute_percentage_error
        outcome = y_test.to_numpy(dtype=float)
        inputs = pipeline[:-1].transform(x_test).shape[1]
        metrics["Adjusted R2"] = (1-(1-metrics["R2"])*(len(outcome)-1)/(len(outcome)-inputs-1)
                                   if len(outcome)>inputs+1 and np.ptp(outcome)>0 else None)
        metrics["MAPE"] = mean_absolute_percentage_error(outcome, pred) if np.all(outcome != 0) else None
        metrics["Explained variance"] = explained_variance_score(outcome, pred)
    else:
        from sklearn.metrics import average_precision_score, cohen_kappa_score, log_loss, matthews_corrcoef
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
        classes = np.unique(y)
        coverage = class_coverage(classes, y_train, y_test)
        per_class = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
        if not coverage['complete']:
            per_class.pop('macro avg', None)
        metrics = {"Accuracy": accuracy_score(y_test, pred), "Precision (weighted)": precision, "Recall (weighted)": recall, "F1 (weighted)": f1, "Confusion matrix": confusion_matrix(y_test, pred, labels=classes).tolist(), "Class labels": [str(c) for c in classes], "Per-class report": per_class}
        metrics["MCC"] = matthews_corrcoef(y_test, pred)
        metrics["Cohen's kappa"] = cohen_kappa_score(y_test, pred)
        metrics["Log loss"] = None
        metrics["Average precision"] = None
        try:
            probabilities = pipeline.predict_proba(x_test) if hasattr(pipeline, "predict_proba") else None
            if probabilities is not None and coverage["complete"]:
                metrics["Log loss"] = log_loss(y_test, probabilities, labels=classes)
            if not coverage['complete'] or len(model.classes_) != len(classes):
                metrics["ROC-AUC note"] = "ROC-AUC requires coverage of each class in both training and evaluation."
            elif len(classes) == 2:
                score = probabilities[:, 1] if probabilities is not None else pipeline.decision_function(x_test)
                metrics["ROC-AUC"] = float(roc_auc_score(y_test == classes[1], score))
                metrics["Average precision"] = average_precision_score(y_test == classes[1], score)
            elif probabilities is not None:
                metrics["ROC-AUC (weighted OVR)"] = float(roc_auc_score(y_test, probabilities, multi_class="ovr", average="weighted", labels=classes))
                encoded = np.asarray(y_test)[:, None] == classes[None, :]
                metrics["Average precision"] = average_precision_score(encoded, probabilities, average="weighted")
            else:
                metrics["ROC-AUC note"] = "This estimator does not expose multiclass probabilities."
        except ValueError as exc:
            metrics["ROC-AUC note"] = str(exc)
    metrics = {k: float(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else (None if isinstance(v, (float, np.floating)) else v) for k, v in metrics.items()}
    overlapping = set(pd.util.hash_pandas_object(x_train, index=False)) & set(pd.util.hash_pandas_object(x_test, index=False))
    warnings = ["Exploratory holdout estimate. Repeated model selection on this holdout biases final performance; reserve independent data for final evaluation."]
    if isinstance(model, (SGDClassifier, SGDRegressor, MLPClassifier, MLPRegressor)) and model.n_iter_ >= model.max_iter:
        warnings.append(f"Training reached the limit of {model.max_iter} iterations. Review feature scaling and the iteration limit in model settings.")
    if exploratory_cleaning:
        warnings.append("Full-dataset cleaning was applied before the split. This run is exploratory; the holdout score may be optimistic because test rows influenced cleaning. Use training-only preparation for evaluation.")
    if coverage and coverage['warning']:
        warnings.append(coverage['warning'])
    if overlapping:
        warnings.append(f"{len(overlapping)} feature-row fingerprints appear in both splits. Review potential duplicate/group leakage; this is not proof of invalid observations.")
    if len(frame) < 100:
        warnings.append("Small dataset: performance estimates may have high variance.")
    if not regression and y.value_counts(normalize=True).max() > .8:
        warnings.append("Target imbalance: accuracy alone may be misleading. Review per-class recall and F1.")
    from sklearn.dummy import DummyClassifier,DummyRegressor
    from sklearn.metrics import balanced_accuracy_score,f1_score
    reference=DummyRegressor() if regression else DummyClassifier(strategy='most_frequent')
    reference.fit(np.zeros((len(y_train),1)),y_train);base=reference.predict(np.zeros((len(y_test),1)))
    baseline={'name':'Training-mean prediction' if regression else 'Majority-class prediction','metric':'RMSE' if regression else 'Accuracy',
        'value':float(np.sqrt(mean_squared_error(y_test,base))) if regression else float(accuracy_score(y_test,base))}
    if coverage:
        metrics.update({'Balanced accuracy': float(balanced_accuracy_score(y_test, pred)) if coverage['complete'] else None,
                        'Macro F1': float(f1_score(y_test, pred, average='macro', zero_division=0)) if coverage['complete'] else None})
    protocol = {'random': 'Random holdout' if regression else 'Stratified holdout',
                'group': 'Grouped holdout', 'time': 'Chronological holdout'}[design['protocol']]
    result=TrainingResult(pipeline, metrics, {"algorithm": algorithm, "target": target, "features": list(x.columns), "preparation":preparation,"tuning":tuning,"fitted_preparation":fitted_preparation_summary(pipeline),"dataset_fingerprint": hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest(), "parameters": model.get_params(), "seed": seed, "test_size": test_size, "training_rows": len(x_train), "test_rows": len(x_test), "seconds": duration, "protocol": protocol, "validation": design, "exploratory_cleaning": bool(exploratory_cleaning), "warnings": warnings})
    from .data import schema_fingerprint
    if isinstance(model, (DecisionTreeClassifier, DecisionTreeRegressor)):
        from sklearn.tree import export_text

        feature_names = result.metadata['fitted_preparation']['encoded_columns']
        result.metadata['decision_tree'] = {
            'rules': export_text(model, feature_names=feature_names, max_depth=6, decimals=6),
            'depth': int(model.get_depth()),
            'leaves': int(model.get_n_leaves()),
            'display_depth': 6,
        }
    result.metadata.update({'dataset_columns':list(frame.columns),'dataset_schema':schema_fingerprint(frame),'test_positions':test_positions.tolist(),'diagnostics':holdout_details(frame,list(x.columns),test_positions,y_test,pred,pipeline,baseline,regression)})
    result.holdout_predictions = [
        [int(row) + 1, scalar(actual), scalar(predicted)]
        for row, actual, predicted in zip(test_positions, y_test, pred)
    ]
    if coverage:
        result.metadata['class_coverage'] = coverage
    checkpoint()
    return result


def compare(frame: pd.DataFrame, target: str, algorithms: list[str], seed: int = 42, preparation=None, test_size: float = .25, exploratory_cleaning=False, validation=None) -> list[TrainingResult]:
    """Identical split and preprocessing protocol; no automatic winner selection."""
    if not algorithms:
        raise ValueError("Choose at least one algorithm.")
    if len({a in REGRESSION for a in algorithms}) != 1:
        raise ValueError("Compare models for the same task only.")
    return [train(frame, target, algorithm, seed,test_size=test_size,preparation=preparation,exploratory_cleaning=exploratory_cleaning,validation=validation) for algorithm in algorithms]


def prediction_inputs(result: TrainingResult, frame: pd.DataFrame):
    """Validate the exact input schema and repeat only stateless type conversion."""
    expected = result.metadata["features"]
    if not frame.columns.is_unique:raise ValueError('Prediction input column names must be unique. Rename repeated columns before predicting.')
    if set(frame.columns) != set(expected):
        missing = sorted(set(expected) - set(frame.columns))
        unexpected = sorted(set(frame.columns) - set(expected))
        raise ValueError(f"Input columns do not match. Missing: {missing}; unexpected: {unexpected}")
    frame = frame[expected].copy()
    transformer = result.pipeline.named_steps["preprocess"]
    output_slices = transformer.output_indices_
    if any(name.startswith('text_') for name in output_slices):
        width = max(columns.stop for columns in output_slices.values())
        if len(frame) * width > 5_000_000:
            raise ValueError('Prepared prediction inputs exceed the local memory budget. Use a smaller batch.')
    numeric = transformer.transformers_[0][2]
    categorical = [column for column in expected if column not in numeric]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if np.isinf(frame[column].to_numpy(dtype=float,na_value=np.nan)).any():raise ValueError(f'Prediction input {column} contains infinity. Correct it or use a missing value for the fitted imputer.')
    for column in categorical:
        frame[column] = frame[column].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return frame


def predict(result: TrainingResult, frame: pd.DataFrame):
    return result.pipeline.predict(prediction_inputs(result,frame))


def cluster(frame: pd.DataFrame, algorithm: str, clusters: int = 3) -> dict:
    """Exploratory full-dataset clustering, distinct from held-out evaluation."""
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    numeric = frame.select_dtypes(include="number")
    if numeric.empty or len(numeric) < 3:
        raise ValueError("Clustering needs numeric features and at least three rows.")
    if len(numeric) > 10000:
        raise ValueError("Use at most 10,000 rows for this exploratory clustering release.")
    values = Pipeline([("impute", SimpleImputer(keep_empty_features=True)), ("scale", StandardScaler())]).fit_transform(numeric)
    if algorithm == "PCA":
        model = PCA(n_components=min(2, values.shape[1]))
        embedding = model.fit_transform(values)
        return {"algorithm": algorithm, "columns": list(numeric.columns), "explained_variance_ratio": model.explained_variance_ratio_.tolist(), "embedding": embedding.tolist(), "protocol": "Exploratory full-dataset projection"}
    factory = {"K-Means": lambda: KMeans(n_clusters=clusters, random_state=42, n_init=10), "DBSCAN": lambda: DBSCAN(), "Hierarchical": lambda: AgglomerativeClustering(n_clusters=clusters)}
    if algorithm not in factory:
        raise ValueError("Unknown clustering algorithm.")
    model = factory[algorithm]()
    labels = model.fit_predict(values)
    valid = labels != -1
    metrics = {"clusters": len(set(labels) - {-1}), "noise_rows": int((~valid).sum())}
    if 1 < len(set(labels[valid])) < valid.sum():
        metrics["Silhouette"] = float(silhouette_score(values[valid], labels[valid], sample_size=min(2000, int(valid.sum())), random_state=42))
        metrics["Davies-Bouldin"] = float(davies_bouldin_score(values[valid], labels[valid]))
    else:
        metrics["metric_note"] = "Silhouette and Davies-Bouldin require at least two non-noise clusters and more observations than clusters."
    if hasattr(model, "inertia_"):
        metrics["Inertia"] = float(model.inertia_)
    return {"algorithm": algorithm, "columns": list(numeric.columns), "metrics": metrics, "labels": labels.tolist(), "protocol": "Exploratory full-dataset clustering; numeric columns only, median imputation and scaling"}
