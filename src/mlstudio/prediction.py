"""Reviewable inference on explicit input mappings with optional probability columns."""
import numpy as np
import pandas as pd
from .training import prediction_inputs


def prediction_table(result,source,mapping=None,allow_extra=False,*,include_probabilities=True):
    expected=result.metadata['features']
    if not 1<=len(source)<=20000:raise ValueError('Prediction preview supports 1–20,000 records. Use a smaller CSV extract.')
    if not source.columns.is_unique:raise ValueError('Prediction input column names must be unique.')
    mapping={c:c for c in expected} if mapping is None else mapping
    if not isinstance(mapping,dict) or set(mapping)!=set(expected) or any(not isinstance(v,str) or v not in source for v in mapping.values()) or len(set(mapping.values()))!=len(mapping):
        raise ValueError('Map each required input to a different existing CSV column.')
    unused=[c for c in source if c not in mapping.values()]
    if unused and not allow_extra:raise ValueError('CSV contains extra columns. Explicitly allow keeping them without using them as model inputs.')
    frame=pd.DataFrame({name:source[mapping[name]].to_numpy() for name in expected})
    x=prediction_inputs(result,frame);pred=result.pipeline.predict(x);out=source.copy(deep=True)
    def new_name(name):
        while name in out:name='_'+name
        return name
    label=new_name('prediction');out[label]=pred
    columns=[]
    if include_probabilities and hasattr(result.pipeline,'predict_proba'):
        if len(source)*len(result.pipeline.named_steps['model'].classes_)>2_000_000:raise ValueError('Probability output exceeds the local memory budget. Use a smaller prediction CSV.')
        probability=result.pipeline.predict_proba(x)
        for j,cls in enumerate(result.pipeline.named_steps['model'].classes_):
            name=new_name('probability_'+str(cls));out[name]=probability[:,j];columns.append(name)
    return out,{'rows':len(out),'prediction_column':label,'probabilities':bool(columns),'probability_columns':columns,
        'unused_columns':unused,'mapping':mapping,'note':'Model probabilities are estimates, not guarantees or calibrated confidence. Models without predict_proba return labels/values only. No training is performed on this CSV.'}


def model_input_hashes(result, source):
    """Normalize representations consistently across model and scoring branches."""
    expected = result.metadata['features']
    if not source.columns.is_unique or not set(expected) <= set(source.columns):
        raise ValueError('Supply all fitted input columns with unique names.')
    inputs = prediction_inputs(result, source[expected])
    numeric = result.pipeline.named_steps['preprocess'].transformers_[0][2]
    for column in numeric:
        values = inputs[column].to_numpy(dtype=float, na_value=np.nan)
        inputs[column] = np.where(values == 0, 0.0, values)
    return pd.util.hash_pandas_object(inputs, index=False)


def external_evaluation(result, source, target):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    from sklearn.utils.multiclass import type_of_target
    from .training import REGRESSION
    from .research import metric_values

    if not 2 <= len(source) <= 8000:
        raise ValueError('External evaluation supports 2–8,000 test records.')
    if target not in source or target in result.metadata['features'] or not source.columns.is_unique:
        raise ValueError('Choose an actual outcome column separate from the model inputs.')
    actual = source[target]
    if actual.isna().any():
        raise ValueError('The test outcome contains missing values.')
    if result.workflow_source_hashes is None:
        raise ValueError('Connect a model trained by a single Workflow learner.')
    hashes = model_input_hashes(result, source)
    overlaps = int(hashes.isin(result.workflow_source_hashes).sum())
    if overlaps == len(source):
        raise ValueError('Every test feature row overlaps the model source. Connect a separate test dataset.')
    output, prediction = prediction_table(result, source, allow_extra=True, include_probabilities=False)
    predicted = output[prediction['prediction_column']]
    regression = result.metadata['algorithm'] in REGRESSION
    model = result.pipeline.named_steps['model']
    confusion = per_class = None
    warnings = []
    if regression or pd.api.types.is_numeric_dtype(predicted):
        actual = pd.to_numeric(actual, errors='raise')
        if not np.isfinite(actual.to_numpy(dtype=float)).all():
            raise ValueError('The test outcome contains nonfinite numbers.')
    if regression:
        scores = metric_values(actual, predicted, 'regression')
    else:
        if not pd.api.types.is_numeric_dtype(predicted):
            actual = actual.astype(str)
            predicted = predicted.astype(str)
        if type_of_target(actual) not in {'binary', 'multiclass'}:
            raise ValueError('External classification evaluation needs discrete actual labels.')
        labels = np.union1d(model.classes_, actual.to_numpy())
        if len(labels) > 200:
            raise ValueError('External evaluation supports at most 200 distinct classes.')
        covered = set(labels) <= set(model.classes_) and set(labels) <= set(actual)
        scores = metric_values(actual, predicted, 'classification', labels, covered)
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=labels, zero_division=0)
        scores['Precision (weighted)'] = float(np.average(precision, weights=support))
        scores['Recall (weighted)'] = float(np.average(recall, weights=support))
        if not covered:
            warnings.append('Some classes are absent from training or this test table. Balanced accuracy and Macro F1 are unavailable.')
        per_class = {'columns': ['Class', 'Precision', 'Recall', 'F1', 'Test records'],
                     'index': list(range(len(labels))),
                     'data': [[str(label), float(p), float(r), float(f), int(n)]
                              for label, p, r, f, n in zip(labels, precision, recall, f1, support)]}
        values = confusion_matrix(actual, predicted, labels=labels).tolist()
        confusion = {'columns': ['Actual class', *[f'Predicted {label}' for label in labels]],
                     'index': list(range(len(labels))),
                     'data': [[str(label), *row] for label, row in zip(labels, values)]}
    note = 'Scores use the connected labelled test data and the existing fitted model.'
    if overlaps:
        unit = 'row' if overlaps == 1 else 'rows'
        warnings.append(f'Review possible leakage from {overlaps} shared feature {unit} in the model source and test table.')
    return output, {'metrics': {'Test records': len(source), **scores}, 'confusion': confusion,
                    'per_class': per_class, 'note': ' '.join([note, *warnings])}
