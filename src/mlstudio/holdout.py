"""Deterministic holdout partitions and the identity contract for their evidence."""
from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd

from .data import schema_fingerprint


@dataclass
class ResearchConfig:
    target: str
    task: str = "classification"
    protocol: str = "random"
    group: str = ""
    time_column: str = ""
    excluded: list[str] = field(default_factory=list)
    folds: int = 3
    repeats: int = 2
    seed: int = 42
    preparation: dict | None = None


def research_options(saved=None):
    defaults = {'protocol':'random', 'group':'', 'time_column':'', 'excluded':[], 'folds':3, 'repeats':2}
    if saved is None:
        return defaults
    if not isinstance(saved, dict) or not set(saved) <= set(defaults):
        raise ValueError('Invalid validation design settings.')
    options = {**defaults, **saved}
    if (options['protocol'] not in ('random', 'group', 'time')
            or not isinstance(options['group'], str) or not isinstance(options['time_column'], str)
            or not isinstance(options['excluded'], list) or not all(isinstance(c, str) for c in options['excluded'])
            or type(options['folds']) is not int or not 2 <= options['folds'] <= 5
            or type(options['repeats']) is not int or not 1 <= options['repeats'] <= 3):
        raise ValueError('Choose a valid validation design with 2–5 folds and 1–3 repeats.')
    return options


def holdout_design(validation=None):
    design = {'protocol': 'random', 'column': ''} if validation is None else validation
    if not isinstance(design, dict) or set(design) != {'protocol', 'column'}:
        raise ValueError('Invalid holdout validation settings.')
    protocol, column = design['protocol'], design['column']
    if (protocol not in ('random', 'group', 'time') or not isinstance(column, str)
            or bool(column) != (protocol != 'random')):
        raise ValueError('Choose a valid validation protocol and its split column.')
    return dict(design)


def model_outcome(labels, regression):
    if labels.isna().any():
        raise ValueError('Target contains missing values. Review these rows before training.')
    if pd.api.types.is_numeric_dtype(labels) and np.isinf(labels.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError('The outcome contains infinite values. Review and correct it before training.')
    if regression:
        try:
            labels = pd.to_numeric(labels, errors='raise')
        except (ValueError, TypeError) as exc:
            raise ValueError('Regression needs a numeric outcome. Review nonnumeric labels or choose classification.') from exc
        if not np.isfinite(labels.to_numpy(dtype=float)).all():
            raise ValueError('The outcome contains infinite values. Review and correct it before training.')
        return labels

    from sklearn.utils.multiclass import type_of_target

    if isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.cat.remove_unused_categories()
    if labels.nunique() < 2:
        raise ValueError('Classification requires at least two classes.')
    try:
        target_type = type_of_target(labels)
    except (ValueError, TypeError) as exc:
        raise ValueError('Outcome labels have mixed or unsupported types. Review them or convert the outcome to text in Prepare data.') from exc
    if target_type.startswith('continuous'):
        raise ValueError('This outcome contains continuous numbers. Choose Regression to predict a quantity.')
    if target_type not in {'binary', 'multiclass'}:
        raise ValueError('Classification needs discrete category labels. Review this outcome or convert its labels to text in Prepare data.')
    return labels


def model_holdout_partition(frame, target, labels, regression, design, test_size, seed=42):
    """Use the same model validation for the preview and the completed training run."""
    if not regression and design['protocol'] == 'random':
        counts = labels.value_counts()
        if counts.min() < 2:
            raise ValueError('Each class needs at least two rows for a stratified split. Review rare classes or choose a suitable outcome.')
        test_rows = int(np.ceil(len(frame) * test_size))
        if len(counts) > min(test_rows, len(frame) - test_rows):
            raise ValueError('There are too many classes for this holdout split. Adjust the test share, use more rows or review the selected outcome.')
    return partition_holdout(frame, target, labels, regression, design, test_size, seed)


def partition_holdout(frame, target, labels, regression, design, test_size, seed):
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    positions = np.arange(len(frame))
    protocol, column = design['protocol'], design['column']
    if protocol == 'random':
        train, test = train_test_split(positions, test_size=test_size,
                                       random_state=seed, stratify=None if regression else labels)
        return train, test, None
    if column not in frame or column == target:
        raise ValueError('In Validation design, select a split column different from the outcome.')
    values = frame[column]
    if protocol == 'group':
        if values.isna().any() or values.nunique() < 2:
            raise ValueError('Grouped validation needs at least two groups with no missing identifiers.')
        groups = pd.factorize(values)[0]
        split = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(split.split(positions, groups=groups))
        split_values = groups
    else:
        if pd.api.types.is_numeric_dtype(values):
            raise ValueError('Chronological validation needs a date/time column, not numeric timestamps.')
        dates = pd.to_datetime(values, errors='coerce', utc=True, format='mixed')
        if dates.isna().any() or dates.nunique() < 2:
            raise ValueError('Chronological validation needs at least two distinct dates with no invalid or missing dates.')
        split_values = dates.array.asi8
        blocks = np.unique(split_values)
        boundary = blocks[-int(np.ceil(len(blocks) * test_size))]
        ordered = np.argsort(split_values, kind='stable')
        train = ordered[split_values[ordered] < boundary]
        test = ordered[split_values[ordered] >= boundary]
    if min(len(train), len(test)) < 2 or len(test) > 8000:
        raise ValueError('This design needs at least two rows per split and at most 8,000 test rows. Adjust the share or use a reviewed extract.')
    if not regression and labels.iloc[train].nunique() != labels.nunique():
        raise ValueError('The training split lacks some outcome classes. Review group or time coverage, or adjust the test share.')
    return train, test, split_values


def tuning_splits(x, y, regression, design, split_values, seed):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit

    protocol = design['protocol']
    if len(x) < 9:
        raise ValueError('Parameter search needs at least nine training rows.')
    if protocol == 'random':
        if not regression and y.value_counts().min() < 3:
            raise ValueError('Parameter search needs at least three training examples per class.')
        splitter = KFold if regression else StratifiedKFold
        return list(splitter(3, shuffle=True, random_state=seed).split(x, y))
    blocks = np.unique(split_values)
    if protocol == 'group':
        if len(blocks) < 3:
            raise ValueError('Grouped parameter search needs at least three groups in the training split.')
        splits = list(GroupKFold(3, shuffle=True, random_state=seed).split(x, groups=split_values))
    else:
        if len(blocks) < 4:
            raise ValueError('Chronological parameter search needs at least four timestamps in the training split.')
        splits = [(np.flatnonzero(np.isin(split_values, blocks[train])),
                   np.flatnonzero(np.isin(split_values, blocks[test])))
                  for train, test in TimeSeriesSplit(3).split(blocks)]
    if not regression and any(y.iloc[train].nunique() != y.nunique() for train, _ in splits):
        raise ValueError('A parameter-search fold lacks some training classes. Review the validation design or turn search off.')
    return splits


def validate_holdout(result, frame):
    """Validate before selecting rows or running inference; never fit any estimator."""
    from .training import TrainingResult
    if not isinstance(result, TrainingResult):
        raise ValueError('Train or open a saved model before inspecting diagnostics.')
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError('Open the original training dataset and version first.')
    meta = result.metadata
    if not isinstance(meta, dict) or meta.get('dataset_columns') != list(frame.columns):
        raise ValueError('Dataset column names or order do not match this model’s recorded schema. Restore the training schema, or train a new model to record it.')
    if meta.get('dataset_schema') != schema_fingerprint(frame):
        raise ValueError('Dataset types or category domains do not match the recorded schema. Restore the training types, or train a new model to record them.')
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
    if fingerprint != meta.get('dataset_fingerprint'):
        raise ValueError('This dataset differs from the training version. Open the same dataset and version used for this model before explaining inputs.')
    positions = meta.get('test_positions')
    if (not isinstance(positions, list) or not positions or len(positions) > 8000
            or any(type(p) is not int or not 0 <= p < len(frame) for p in positions)
            or len(positions) != len(set(positions)) or type(meta.get('test_rows')) is not int
            or len(positions) != meta['test_rows']):
        raise ValueError('This model has no valid recorded holdout manifest. Train a new model to create diagnostics.')
    features, target = meta.get('features'), meta.get('target')
    if (not isinstance(features, list) or not features or any(not isinstance(c, str) for c in features)
            or len(features) != len(set(features)) or not isinstance(target, str)
            or target not in frame or any(c not in frame for c in features) or target in features):
        raise ValueError('The saved model input and outcome columns do not match this dataset.')
    preprocess = result.pipeline.named_steps.get('preprocess')
    if list(getattr(preprocess, 'feature_names_in_', [])) != features:
        raise ValueError('The recorded feature schema differs from the fitted prediction pipeline.')
    if frame.iloc[positions][target].isna().any():
        raise ValueError('Recorded holdout outcomes contain missing values. Review the dataset and train again.')
    return features, target, positions
