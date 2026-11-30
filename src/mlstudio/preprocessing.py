"""Exact evidence and reversible-change previews for the preprocessing workspace.

These helpers are pure: callers own applying a reviewed operation to DatasetVersions.
IQR bounds and exploratory imputation use the full active dataset, so model evaluation
must reject these fitted whole-data transformations until they have been undone.
"""
from dataclasses import asdict, is_dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import numpy as np
import pandas as pd

from .data import Transformation
from .quality_rules import label_masks


EXPLORATORY_OPERATIONS = frozenset({
    "Cap outliers (IQR)", "Remove outlier rows (IQR)", "Fill missing",
    "Normalize feature", "Discretize feature", "One-hot encode",
    "Remove sparse feature", "Remove constant feature",
    "Transform measurement", "Encode category", "Calculate feature", "Extract date part",
})
NEW_OPERATIONS = frozenset({"Cap outliers (IQR)", "Remove outlier rows (IQR)", "Drop missing rows"})
PREVIEW_LIMIT = 30
PREVIEW_COLUMNS = 20
OUTLIER_CAUTION = (
    "The 1.5 × IQR rule identifies unusual values, not confirmed mistakes. "
    "Real extremes can be useful; capping or deleting them may bias the data. "
    "Bounds are fitted on all active rows. Undo this exploratory change before "
    "model evaluation and fit learned preprocessing within training folds instead."
)


def _check_frame(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Import a dataset with at least one row and column first.")
    if not frame.columns.is_unique:
        raise ValueError("Resolve duplicate column names before preprocessing.")


def _column(frame, column):
    if not isinstance(column, str) or column not in frame:
        raise ValueError("Choose a column from the active dataset.")
    return frame[column]


def normalization_parameters(frame, column, method):
    """Fit a reversible one-column scaler on observed finite values."""
    series = _column(frame, column)
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError("Normalization requires a numeric feature column.")
    if method not in {"minmax", "standard", "robust", "maxabs"}:
        raise ValueError("Choose Min–Max, standard, robust, or max-absolute normalization.")
    if pd.api.types.is_integer_dtype(series) and series.dropna().map(lambda v: abs(int(v)) > 2**53).any():
        raise ValueError("This column contains integers beyond exact floating-point precision and cannot be normalized safely.")
    values = series.dropna().to_numpy(dtype="float64")
    if not values.size:
        raise ValueError("This feature has no observed values to normalize.")
    if not np.isfinite(values).all():
        raise ValueError("Replace infinite values before normalization.")
    if method == "minmax":
        center, scale = float(values.min()), float(values.max() - values.min())
    elif method == "standard":
        center, scale = float(values.mean()), float(values.std(ddof=0))
    elif method == "robust":
        center = float(np.median(values))
        q1, q3 = np.quantile(values, [.25, .75])
        scale = float(q3 - q1)
    else:
        center, scale = 0.0, float(np.abs(values).max())
    # Constant and zero-IQR inputs map to their centered value and remain invertible.
    if scale == 0:
        scale = 1.0
    if not math.isfinite(center) or not math.isfinite(scale):
        raise ValueError("Normalization statistics are outside the supported numeric range.")
    return {"method": method, "column": column, "center": center, "scale": scale}


def _operation_settings(value):
    try:
        settings = json.loads(value) if value else {}
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Preprocessing settings are invalid.") from exc
    if not isinstance(settings, dict):
        raise ValueError("Preprocessing settings must be an object.")
    return settings


def numeric_range_mask(series, settings):
    """Rows kept by inclusive, user-entered bounds. Keep integer IDs exact."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError("Choose a numeric column for the range filter.")
    keep_missing = settings.get("keep_missing", False)
    if type(keep_missing) is not bool:
        raise ValueError("Choose whether to keep missing values.")

    def bound(key):
        raw = settings.get(key)
        if raw is None or raw == "":
            return None
        try:
            number = Decimal(str(raw))
        except InvalidOperation as exc:
            raise ValueError("Range bounds must be finite numbers.") from exc
        if not number.is_finite() or not math.isfinite(float(number)):
            raise ValueError("Range bounds must be finite numbers.")
        return number

    lower, upper = bound("lower"), bound("upper")
    if lower is None and upper is None:
        raise ValueError("Enter a lower or upper bound.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("The lower bound must be at most the upper bound.")
    integer = pd.api.types.is_integer_dtype(series)
    keep = series.notna()
    if lower is not None:
        keep &= series.ge(math.ceil(lower) if integer else float(lower))
    if upper is not None:
        keep &= series.le(math.floor(upper) if integer else float(upper))
    if keep_missing:
        keep |= series.isna()
    return keep.to_numpy(dtype=bool)


def transformation_steps(transformations):
    for operation in transformations:
        if operation["operation"] == "Apply preprocessing pipeline":
            yield from transformation_steps(_operation_settings(operation["value"])["batch_operations"])
        else:
            yield operation


def active_normalizations(transformations):
    """Return the latest still-active reversible normalization per column."""
    stacks = {}
    for item in transformation_steps(transformations):
        operation = item.get("operation")
        columns = item.get("columns") or []
        if operation == "Normalize feature" and len(columns) == 1:
            stacks.setdefault(columns[0], []).append(_operation_settings(item.get("value", "")))
        elif operation == "De-normalize feature" and len(columns) == 1:
            settings = _operation_settings(item.get("value", ""))
            stack = stacks.get(columns[0], [])
            if stack and stack[-1] == settings:
                stack.pop()
        elif operation == "Rename column" and len(columns) == 1:
            old = columns[0]
            new = str(item.get("value", "")).strip()
            if old in stacks and new:
                stack = stacks.pop(old)
                for settings in stack:
                    settings["column"] = new
                stacks[new] = stack
        elif operation in {"Drop columns", "Remove sparse feature", "Remove constant feature",
                           "Discretize feature", "One-hot encode", "Convert to numeric",
                           "Convert to text", "Convert to category", "Convert to datetime", "Transform measurement", "Encode category"}:
            for column in columns:
                stacks.pop(column, None)
        elif operation == "Keep columns":
            stacks = {column: stack for column, stack in stacks.items() if column in columns}
    return {column: stack[-1] for column, stack in stacks.items() if stack}


def _finite_numeric(frame, column):
    series = _column(frame, column)
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError("IQR outlier review needs a numeric measurement, not a category or Boolean.")
    return series.replace([np.inf, -np.inf], np.nan)


def _number(value):
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else None


def iqr_evidence(frame, column):
    """Return a positional boolean mask and JSON-safe 1.5-IQR evidence.

    Missing and infinite entries are excluded; infinity has its own review action.
    An IQR of zero still uses the stated fences rather than inventing a fallback.
    """
    series = _finite_numeric(frame, column)
    count = int(series.notna().sum())
    if count:
        q1, q3 = series.quantile([.25, .75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        if not all(math.isfinite(float(v)) for v in [q1, q3, iqr, lower, upper]):
            raise ValueError("IQR bounds exceed the numeric range. Review or rescale these measurements first.")
        mask = ((series < lower) | (series > upper)).fillna(False).to_numpy(dtype=bool)
    else:
        q1 = q3 = iqr = lower = upper = np.nan
        mask = np.zeros(len(frame), dtype=bool)
    return mask, {"column": column, "q1": _number(q1), "q3": _number(q3), "iqr": _number(iqr),
                  "lower": _number(lower), "upper": _number(upper), "finite_count": count,
                  "missing_count": int(frame[column].isna().sum()),
                  "infinite_count": int(frame[column].isin([np.inf, -np.inf]).sum()),
                  "outlier_count": int(mask.sum()), "multiplier": 1.5,
                  "method": "Finite values outside Q1 − 1.5 × IQR or Q3 + 1.5 × IQR"}


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        # Embedded WebEngine parses JSON numbers as doubles. Preserve exact
        # digits in evidence tables when adjacent integer IDs would round together.
        integer = int(value)
        return integer if abs(integer) <= 2**53 - 1 else str(integer)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    return str(value)[:1000]


def _preview(frame, positions, preferred=()):
    names = [c for c in preferred if c in frame]
    names += [c for c in frame if c not in names]
    names = names[:PREVIEW_COLUMNS]
    chosen = list(positions)[:PREVIEW_LIMIT]
    subset = frame.iloc[chosen][names]
    values = [[_json_value(v) for v in row] for row in subset.itertuples(index=False, name=None)]
    truncated = sum(isinstance(v, str) and len(v) > 1000 for row in subset.itertuples(index=False, name=None) for v in row)
    return {"columns": list(names), "index": [str(frame.index[i]) for i in chosen],
            "positions": [int(i) + 1 for i in chosen], "data": values,
            "shown_rows": len(chosen), "omitted_columns": max(0, len(frame.columns) - len(names)),
            "truncated_cells": int(truncated)}


def _finding_mask(frame, issue):
    title = issue.get("title", "")
    columns = issue.get("columns", [])
    if not isinstance(columns, list) or any(c not in frame for c in columns):
        raise ValueError("This finding refers to columns outside the active dataset. Refresh the findings.")
    mask = np.zeros(len(frame), dtype=bool)
    bounds = []
    flagged_cells = {}
    exact = True
    scope = "Exact rows matching this detection rule."
    if title == "Repeated rows":
        mask = frame.duplicated(keep="first").to_numpy(dtype=bool)
        scope = "Extra exact duplicate rows, excluding the first copy. Repeated observations may be legitimate."
    elif title in {"Potential outliers", "Skewed numeric distribution"}:
        for c in columns:
            outliers, detail = iqr_evidence(frame, c)
            bounds.append(detail)
            if title == "Potential outliers":
                mask |= outliers
                # The table renders at most PREVIEW_LIMIT rows; keep cell-level
                # styling metadata bounded per column on large datasets.
                for position in np.flatnonzero(outliers)[:PREVIEW_LIMIT]:
                    flagged_cells.setdefault(int(position) + 1, []).append(c)
            else:
                mask |= _finite_numeric(frame, c).notna().to_numpy(dtype=bool)
        if title == "Skewed numeric distribution":
            scope = "Finite values used to describe the distribution; these rows are not individually identified as errors."
    elif title == "Missing values":
        mask = frame[columns].isna().any(axis=1).to_numpy(dtype=bool) if columns else frame.isna().any(axis=1).to_numpy(dtype=bool)
    elif title == "Infinite numeric values":
        for c in columns:
            mask |= frame[c].isin([np.inf, -np.inf]).to_numpy(dtype=bool)
    elif title == "Surrounding whitespace":
        for c in columns:
            mask |= label_masks(frame[c])['whitespace']
    elif title == "Possibly mixed numeric values":
        for c in columns:
            mask |= label_masks(frame[c])['mixed_numeric']
    elif title == "Equivalent category labels":
        for c in columns:
            mask |= label_masks(frame[c])['equivalent']
        scope = "Rows belonging to normalized labels with multiple original spellings. Review their meaning before merging them."
    elif title in {"Empty or constant column", "High cardinality / possible identifier"}:
        mask[:] = True
        scope = "Column-level finding: the preview shows context, not proof that individual records are wrong."
    else:
        exact = False
        mask[:] = True
        scope = "Dataset-level/context preview. This finding does not identify an exact set of erroneous rows."
    return mask, bounds, exact, scope, flagged_cells


def inspect_finding(frame, issue):
    """Explain an analyzer finding using exact current-data masks, not evidence samples."""
    _check_frame(frame)
    if is_dataclass(issue):
        issue = asdict(issue)
    if not isinstance(issue, dict):
        raise ValueError("Choose a data-quality finding first.")
    mask, bounds, exact, scope, flagged_cells = _finding_mask(frame, issue)
    positions = np.flatnonzero(mask)
    title = str(issue.get("title", "Dataset review"))
    actions = {
        "Potential outliers": ["Cap outliers (IQR)", "Remove outlier rows (IQR)"],
        "Missing values": ["Fill missing", "Drop missing rows"],
        "Repeated rows": ["Remove duplicates"],
        "Surrounding whitespace": ["Trim whitespace"],
        "Equivalent category labels": ["Trim whitespace", "Lowercase labels"],
        "Infinite numeric values": ["Replace infinity with missing"],
        "Empty or constant column": ["Drop columns"],
    }.get(title, [])
    caution = OUTLIER_CAUTION if title == "Potential outliers" else str(issue.get("risk", "Review the data meaning before changing it."))
    return {"id": str(issue.get("id", "")), "title": title, "columns": issue.get("columns", []),
            "affected_count": int(mask.sum()) if exact else None, "total_rows": len(frame),
            "reported_count": int(issue.get("count", 0)), "exact_mask": exact,
            "preview": _preview(frame, positions, issue.get("columns", [])),
            "preview_limit": PREVIEW_LIMIT, "scope": scope, "bounds": bounds,
            "all_columns": bool(issue.get("all_columns", False)),
            "flagged_cells": flagged_cells, "flagged_cells_total": sum(item["outlier_count"] for item in bounds),
            "method": str(issue.get("method", "")), "explanation": str(issue.get("explanation", "")),
            "recommendation": str(issue.get("recommendation", "")), "caution": caution,
            "actions": actions,
            "automatic_training": title == "Missing values",
            "training_note": "Model training already fits median/mode imputation, category encoding and scaling inside the training split. Prefer that to whole-data imputation." if title == "Missing values" else "",
            "preview_note": "At most 30 matching/context rows and 20 columns are shown. Active positions are 1-based; retained index labels may differ. Long text is truncated at 1,000 characters."}


def apply_operation(frame, operation, column="", value=""):
    """Return changed data without mutating frame; reject empty outputs and bad input."""
    _check_frame(frame)
    multi_outlier=isinstance(operation,str) and operation in {"Cap outliers (IQR) across columns","Remove outlier rows (IQR) across columns"}
    if not isinstance(operation, str) or (not isinstance(column, str) and not (multi_outlier and isinstance(column,list))) or not isinstance(value, str):
        raise ValueError("Choose a valid preprocessing operation and text value.")
    settings = _operation_settings(value) if operation in {
        "Normalize feature", "De-normalize feature", "Discretize feature", "One-hot encode",
        "Randomize rows", "Remove sparse feature", "Remove constant feature", "Filter numeric range",
    } else {}
    if multi_outlier:
        if not column or len(column)!=len(set(column)):
            raise ValueError("Choose distinct numeric columns for outlier treatment.")
        mask=np.zeros(len(frame),dtype=bool)
        evidence=[]
        for name in column:
            current,detail=iqr_evidence(frame,name)
            if not detail["finite_count"]:
                raise ValueError(f"{name} has no finite numeric values for IQR treatment.")
            mask|=current
            evidence.append((name,current,detail))
        if operation=="Remove outlier rows (IQR) across columns":
            if not mask.any():
                raise ValueError("No IQR outlier rows remain in the selected columns.")
            result=frame.iloc[np.flatnonzero(~mask)].reset_index(drop=True)
        else:
            result=frame.copy(deep=True)
            for name,current,detail in evidence:
                if not current.any():
                    continue
                if pd.api.types.is_integer_dtype(frame[name]) and frame[name].dropna().map(lambda v: abs(int(v)) > 2**53).any():
                    raise ValueError(f"{name} contains integers beyond the exact floating-point range; review it separately.")
                numeric=result[name].astype("float64")
                positions=np.flatnonzero(current)
                numeric.iloc[positions]=numeric.iloc[positions].clip(detail["lower"],detail["upper"])
                result[name]=numeric
    elif operation in {"Cap outliers (IQR)", "Remove outlier rows (IQR)"}:
        mask, bounds = iqr_evidence(frame, column)
        if not bounds["finite_count"]:
            raise ValueError("This column has no finite numeric values for IQR outlier treatment.")
        result = frame.copy(deep=True)
        if operation == "Cap outliers (IQR)":
            if not mask.any():
                return result
            if pd.api.types.is_integer_dtype(frame[column]) and frame[column].dropna().map(lambda v: abs(int(v)) > 2**53).any():
                raise ValueError("These integers exceed the exact floating-point range. Review the measurement or exclude this identifier instead of capping it.")
            # Float output allows noninteger quartile fences for integer measurements.
            numeric = result[column].astype("float64")
            numeric.iloc[np.flatnonzero(mask)] = numeric.iloc[np.flatnonzero(mask)].clip(bounds["lower"], bounds["upper"])
            result[column] = numeric
        else:
            result = result.iloc[np.flatnonzero(~mask)].reset_index(drop=True)
    elif operation == "Drop missing rows":
        if column:
            _column(frame, column)
        result = frame.dropna(subset=[column] if column else None).reset_index(drop=True)
    elif operation == "Normalize feature":
        series = _column(frame, column)
        params = settings if "center" in settings or "scale" in settings else normalization_parameters(frame, column, settings.get("method", "minmax"))
        if params.get("column") != column or params.get("method") not in {"minmax", "standard", "robust", "maxabs"}:
            raise ValueError("Normalization settings do not match this feature.")
        try:
            center, scale = float(params["center"]), float(params["scale"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Normalization settings are incomplete.") from exc
        if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Normalization settings are invalid.")
        result = frame.copy(deep=True)
        normalized = (series.astype("float64") - center) / scale
        if not np.isfinite(normalized.dropna().to_numpy(dtype="float64")).all():
            raise ValueError("Normalization exceeded the supported numeric range.")
        result[column] = normalized
    elif operation == "De-normalize feature":
        series = _column(frame, column)
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError("De-normalization requires the normalized numeric feature.")
        if settings.get("column") != column or settings.get("method") not in {"minmax", "standard", "robust", "maxabs"}:
            raise ValueError("Choose the saved normalization for this feature.")
        try:
            center, scale = float(settings["center"]), float(settings["scale"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Saved normalization statistics are incomplete.") from exc
        if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Saved normalization statistics are invalid.")
        result = frame.copy(deep=True)
        restored = series.astype("float64") * scale + center
        if not np.isfinite(restored.dropna().to_numpy(dtype="float64")).all():
            raise ValueError("De-normalization exceeded the supported numeric range.")
        result[column] = restored
    elif operation == "Discretize feature":
        series = _column(frame, column)
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError("Discretization requires a numeric feature.")
        method, bins = settings.get("method", "quantile"), settings.get("bins", 5)
        if method not in {"quantile", "uniform", "kmeans"} or type(bins) is not int or not 2 <= bins <= 50:
            raise ValueError("Choose quantile, equal-width or K-means bins and a bin count from 2 to 50.")
        finite = series.dropna().to_numpy(dtype="float64")
        if not finite.size or not np.isfinite(finite).all():
            raise ValueError("Discretization needs observed finite values; replace infinities first.")
        if np.unique(finite).size < 2:
            raise ValueError("A constant feature cannot be divided into bins.")
        if method == "quantile":
            codes = pd.qcut(series, q=bins, labels=False, duplicates="drop")
            actual = int(codes.max()) + 1
            labels = [f"Q{i + 1}" for i in range(actual)]
        elif method == "kmeans":
            from sklearn.preprocessing import KBinsDiscretizer
            mask = series.notna()
            model = KBinsDiscretizer(n_bins=min(bins, np.unique(finite).size), encode="ordinal",
                                     strategy="kmeans", subsample=20000, random_state=42)
            encoded = model.fit_transform(finite.reshape(-1, 1)).ravel()
            codes = pd.Series(np.nan, index=series.index)
            codes.loc[mask] = encoded
            labels = [f"Bin {i + 1}" for i in range(model.n_bins_[0])]
        else:
            codes, edges = pd.cut(series, bins=bins, labels=False, retbins=True, duplicates="drop", include_lowest=True)
            labels = [f"Bin {i + 1}" for i in range(len(edges) - 1)]
        result = frame.copy(deep=True)
        result[column] = pd.Categorical(codes.map(lambda code: labels[int(code)] if pd.notna(code) else None),
                                         categories=labels, ordered=True)
    elif operation == "One-hot encode":
        series = _column(frame, column)
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            raise ValueError("Choose a category or Boolean feature to one-hot encode.")
        if int(series.nunique(dropna=True)) > 100:
            raise ValueError("This category has over 100 levels. Group rare labels before encoding.")
        dummies = pd.get_dummies(series.astype(object), prefix=column, prefix_sep=" = ",
                                 dummy_na=bool(series.isna().any()), dtype="uint8")
        # Pandas stringifies mixed categories for labels. Values such as 1 and
        # "1", or the literal "nan" and a missing category, can collide. Keep
        # every indicator distinct with a stable suffix when labels collide.
        labels = []
        used = set()
        for label in map(str, dummies.columns):
            candidate = label
            suffix = 2
            while candidate in used:
                candidate = f"{label} [{suffix}]"
                suffix += 1
            labels.append(candidate)
            used.add(candidate)
        dummies.columns = labels
        remaining = [name for name in frame.columns if name != column]
        if set(dummies.columns) & set(remaining):
            raise ValueError("Generated one-hot column names already exist. Rename the conflicting columns first.")
        position = frame.columns.get_loc(column)
        result = frame.drop(columns=[column]).copy(deep=True)
        for offset, name in enumerate(dummies.columns):
            result.insert(position + offset, name, dummies[name].to_numpy(copy=True))
    elif operation == "Filter numeric range":
        keep = numeric_range_mask(_column(frame, column), settings)
        result = frame.iloc[keep].reset_index(drop=True)
    elif operation == "Randomize rows":
        seed = settings.get("seed", 42)
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Random seed must be an integer from 0 to 4,294,967,295.")
        result = frame.sample(frac=1, random_state=seed).reset_index(drop=True)
    elif operation == "Remove sparse feature":
        series = _column(frame, column)
        threshold = settings.get("minimum_missing_fraction", .5)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not .05 <= threshold <= 1:
            raise ValueError("Choose a missing-value threshold from 5% to 100%.")
        fraction = float(series.isna().mean())
        if fraction < threshold:
            raise ValueError(f"This feature is {fraction:.1%} missing, below the selected {threshold:.0%} removal threshold.")
        result = frame.drop(columns=[column]).copy(deep=True)
    elif operation == "Remove constant feature":
        series = _column(frame, column)
        if series.nunique(dropna=True) > 1:
            raise ValueError("This feature changes across rows, so it is not constant.")
        result = frame.drop(columns=[column]).copy(deep=True)
    else:
        global_operation = operation in {"Remove duplicates","Select row positions","Randomize rows"}
        if not global_operation:
            _column(frame, column)
        result = Transformation(operation, [] if global_operation else [column], value).preview(frame)
    if result.empty:
        raise ValueError("This change would remove every row or column. Keep at least one row and column.")
    return result


def _equal_cells(before, after):
    # Compare actual values rather than requiring identical categorical domains.
    # Work one column at a time so a wide frame need not be copied into objects.
    equal = np.empty(before.shape, dtype=bool)
    for i, column in enumerate(before.columns):
        left, right = before[column], after[column]
        if isinstance(left.dtype, pd.CategoricalDtype):
            left = left.astype(object)
        if isinstance(right.dtype, pd.CategoricalDtype):
            right = right.astype(object)
        same = left.eq(right) | (left.isna() & right.isna())
        equal[:, i] = same.fillna(False).to_numpy(dtype=bool)
    return equal


def preview_change(frame, operation, column="", value="", target="", task="classification"):
    """JSON-safe affected-row before/after preview, with an operations replay record."""
    operation_value = value
    if operation == "Normalize feature":
        settings = _operation_settings(value)
        params = settings if "center" in settings or "scale" in settings else normalization_parameters(frame, column, settings.get("method", "minmax"))
        operation_value = json.dumps(params, allow_nan=False, separators=(",", ":"))
    proposed = apply_operation(frame, operation, column, operation_value)
    columns = [] if operation in {"Remove duplicates", "Randomize rows"} or not column else [column]
    bounds = []
    removed_rows = len(frame) - len(proposed)
    changed_cells = 0
    if operation in {"Cap outliers (IQR)", "Remove outlier rows (IQR)"}:
        mask, detail = iqr_evidence(frame, column)
        bounds = [detail]
    elif operation == "Drop missing rows":
        mask = (frame[[column]] if column else frame).isna().any(axis=1).to_numpy(dtype=bool)
    elif operation == "Remove duplicates":
        mask = frame.duplicated(keep="first").to_numpy(dtype=bool)
    elif operation == "Randomize rows":
        mask = np.ones(len(frame), dtype=bool)
        changed_cells = int((~_equal_cells(frame, proposed)).sum())
    elif operation == 'Select row positions':
        positions=json.loads(value)
        mask=~np.isin(np.arange(len(frame)),positions)
    elif operation == "Filter rows":
        mask = ~frame[column].astype("string").str.contains(value, regex=False, case=False, na=False).to_numpy(dtype=bool)
    elif operation == "Filter numeric range":
        mask = ~numeric_range_mask(frame[column], _operation_settings(value))
    elif operation == "One-hot encode":
        mask = np.ones(len(frame), dtype=bool)
        changed_cells = len(frame)
    elif operation in {"Drop columns", "Rename column", "Remove sparse feature", "Remove constant feature"}:
        mask = np.ones(len(frame), dtype=bool)
    else:
        equal = _equal_cells(frame, proposed)
        changed_cells = int((~equal).sum())
        mask = (~equal).any(axis=1)
    if operation == "Cap outliers (IQR)":
        changed_cells = int((~_equal_cells(frame, proposed)).sum())
    affected = np.flatnonzero(mask)
    aligned = len(frame) == len(proposed) and operation not in {"Select row positions", "Randomize rows"}
    preferred_after = [value.strip()] if operation == "Rename column" else columns
    if operation == "One-hot encode":
        preferred_after = [name for name in proposed.columns if name.startswith(f"{column} = ")]
    after_positions = affected if aligned else np.arange(min(PREVIEW_LIMIT, len(proposed)))
    types = [{"column": str(c), "before": str(frame[c].dtype), "after": str(proposed[c].dtype)}
             for c in frame.columns if c in proposed and frame[c].dtype != proposed[c].dtype]
    summary = {"before_rows": len(frame), "after_rows": len(proposed), "before_columns": len(frame.columns),
               "after_columns": len(proposed.columns), "affected_rows": int(mask.sum()),
               "changed_cells": changed_cells, "removed_rows": max(0, removed_rows),
               "removed_columns": max(0, len(frame.columns) - len(proposed.columns)),
               "before_missing": int(frame.isna().sum().sum()), "after_missing": int(proposed.isna().sum().sum()),
               "before_duplicates": int(frame.duplicated().sum()), "after_duplicates": int(proposed.duplicated().sum())}
    if operation == 'Fill missing':
        try:settings=json.loads(value) if value else {}
        except (TypeError,json.JSONDecodeError):settings={}
        requested=settings.get('method','auto') if isinstance(settings,dict) else 'auto'
        numeric=pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])
        selected=('median' if numeric else 'most_frequent') if requested=='auto' else ('most_frequent' if requested=='mode' else requested)
        summary['fill_method']={'median':'Median','mean':'Mean','most_frequent':'Most frequent','constant':'Constant'}.get(selected,'Automatic')
    if bounds:
        finite = proposed[column].replace([np.inf, -np.inf], np.nan)
        rule_after = ((finite < bounds[0]["lower"]) | (finite > bounds[0]["upper"])).fillna(False)
        summary["outliers_before"] = bounds[0]["outlier_count"]
        summary["outliers_after_original_bounds"] = int(rule_after.sum())
    caution = OUTLIER_CAUTION if operation in {"Cap outliers (IQR)", "Remove outlier rows (IQR)"} else (
        "Whole-data imputation is exploratory. Undo it before evaluation; model pipelines fit imputation within training splits."
        if operation == "Fill missing" else "Review these changes and column meaning before applying. The original CSV is preserved."
    )
    receipt = cleaning_receipt(frame, proposed, summary, column, operation)
    after_target = value.strip() if operation == 'Rename column' and target == column else target
    receipt['target_shift'] = target_shift(frame, proposed, target, task, after_target)
    if operation == "Randomize rows":
        operation_value = json.dumps(_operation_settings(value) or {"seed": 42}, allow_nan=False, separators=(",", ":"))
    elif operation == "De-normalize feature":
        operation_value = json.dumps(_operation_settings(value), allow_nan=False, separators=(",", ":"))
    elif operation in {"Discretize feature", "Remove sparse feature", "Remove constant feature", "One-hot encode"}:
        operation_value = json.dumps(_operation_settings(value), allow_nan=False, separators=(",", ":"))
    return {"receipt": receipt, "operation": {"operation": operation, "columns": columns, "value": operation_value},
            "operations": [{"operation": operation, "columns": columns, "value": operation_value}],
            "column": column, "before": _preview(frame, affected, columns),
            "after": _preview(proposed, after_positions, preferred_after), "summary": summary,
            "bounds": bounds, "type_changes": types, "aligned_rows": aligned,
            "after_scope": ("Rows are deterministically shuffled; positions intentionally differ." if operation == "Randomize rows" else
                "Same active row positions after the proposed change." if aligned else
                "The After table shows retained rows numbered by their positions in the proposed dataset; these are not aligned to the removed rows shown on the left because those records no longer exist."),
            "caution": caution, "exploratory": operation in EXPLORATORY_OPERATIONS,
            "note": "Preview only; no data has changed. At most 30 rows and 20 columns are displayed. "
                "IQR after-counts use the original fences; refreshing analysis recomputes fences and may flag different values."}


def preview_bulk_change(frame, kind, operation="", method="median", target="", task="classification"):
    """Build one reversible preview for every current finding in a supported category."""
    _check_frame(frame)
    plan=[]
    bounds=[]
    changed_cells=0
    fill_label=""
    exploratory=False
    target_missing=False
    if kind=="missing":
        columns=[str(c) for c in frame if frame[c].isna().any()]
        if not columns:
            raise ValueError("No missing values remain in the active dataset.")
        target_missing=target in columns
        if target_missing:
            plan.append({"operation":"Drop missing rows","columns":[target],"value":""})
        feature_columns=[c for c in columns if c!=target or not target_missing]
        fitting_frame=apply_operation(frame,"Drop missing rows",target) if target_missing else frame
        feature_columns=[c for c in feature_columns if fitting_frame[c].isna().any()]
        empty_columns=[c for c in feature_columns if fitting_frame[c].isna().all()]
        if empty_columns:
            names=', '.join(empty_columns[:8])
            raise ValueError(f"Cannot infer a fill value for entirely empty columns: {names}. Choose a constant or remove those columns first.")
        numeric_method=method if method in {"median","mean","most_frequent"} else "median"
        numeric_columns=[c for c in feature_columns if pd.api.types.is_numeric_dtype(fitting_frame[c]) and not pd.api.types.is_bool_dtype(fitting_frame[c])]
        category_columns=[c for c in feature_columns if c not in numeric_columns]
        if numeric_columns:
            plan.append({"operation":"Fill missing","columns":numeric_columns,"value":json.dumps({"method":numeric_method},allow_nan=False)})
        if category_columns:
            plan.append({"operation":"Fill missing","columns":category_columns,"value":json.dumps({"method":"most_frequent"},allow_nan=False)})
        title="Missing values"
        action="Fill missing" if feature_columns else "Drop missing rows"
        label="Fix all missing values"
        numeric_label={"median":"Median","mean":"Mean","most_frequent":"Most frequent (mode)"}[numeric_method]
        fill_label=f"{numeric_label} for numbers · most frequent for categories"
        note=("Missing feature values are filled by column type. Rows missing the selected outcome are removed so labels are never guessed."
              if target_missing else "Missing values are filled by column type. The selected outcome column is left unchanged.")
        exploratory=bool(feature_columns)
        mask=frame[columns].isna().any(axis=1).to_numpy()
        changed_cells=sum(int(fitting_frame[c].isna().sum()) for c in feature_columns)
        applied_operations=[step["operation"] for step in plan]
    elif kind=="outliers":
        if operation not in {"Cap outliers (IQR)","Remove outlier rows (IQR)"}:
            raise ValueError("Choose whether to cap outliers or remove rows flagged by the IQR rule.")
        columns=[]
        combined=np.zeros(len(frame),dtype=bool)
        for column in frame.select_dtypes(include="number").columns:
            if pd.api.types.is_bool_dtype(frame[column]):
                continue
            current,evidence=iqr_evidence(frame,column)
            if evidence["outlier_count"]:
                columns.append(str(column));bounds.append(evidence);combined|=current
        if not columns:
            raise ValueError("No IQR outlier values remain in numeric columns.")
        if operation=="Cap outliers (IQR)":
            plan=[{"operation":"Cap outliers (IQR) across columns","columns":columns,"value":""}]
        else:
            plan=[{"operation":"Remove outlier rows (IQR) across columns","columns":columns,"value":""}]
            if not (~combined).any():
                raise ValueError("Every row is flagged by at least one selected column. No rows were removed; review the columns separately.")
        title="Potential outliers";action=operation
        label="Cap outliers across all flagged columns" if operation=="Cap outliers (IQR)" else "Remove rows flagged across all outlier columns"
        note=("Each column uses its own current 1.5 × IQR limits. Capping preserves rows; the flagged values are limited to their column's fences."
              if operation=="Cap outliers (IQR)" else "Rows flagged in any selected column are removed once. Each column's limits are calculated from the same original dataset.")
        mask=combined
        exploratory=True
        applied_operations=[operation]
    elif kind=="duplicates":
        columns=[str(c) for c in frame.columns]
        mask=frame.duplicated(keep="first").to_numpy(dtype=bool)
        if not mask.any():
            raise ValueError("No repeated rows remain in the active dataset.")
        plan=[{"operation":"Remove duplicates","columns":[],"value":""}]
        title="Repeated rows";action="Remove duplicates";label="Remove all repeated rows"
        note="Exact duplicate records are removed together, keeping the first copy of each. Review whether repeated observations are meaningful before applying."
        applied_operations=["Remove duplicates"]
    elif kind in {"whitespace","equivalent_labels","infinity"}:
        columns=[]
        mask=np.zeros(len(frame),dtype=bool)
        if kind=="infinity":
            title="Infinite numeric values"
            for column in frame.select_dtypes(include="number").columns:
                current=frame[column].isin([np.inf,-np.inf]).to_numpy(dtype=bool)
                if current.any():columns.append(str(column));mask|=current
            plan=[{"operation":"Replace infinity with missing","columns":columns,"value":""}] if columns else []
            action="Replace infinity with missing";label="Replace every infinite value"
            note="Positive and negative infinity are replaced with missing values in every affected numeric column. Choose a missing-value strategy afterward; these values are not imputed in this step."
            applied_operations=["Replace infinity with missing"]
        else:
            issue_title="Surrounding whitespace" if kind=="whitespace" else "Equivalent category labels"
            title=issue_title
            for column in frame.columns:
                if not (pd.api.types.is_object_dtype(frame[column]) or pd.api.types.is_string_dtype(frame[column]) or isinstance(frame[column].dtype,pd.CategoricalDtype)):
                    continue
                evidence=label_masks(frame[column])
                key="whitespace" if kind=="whitespace" else "equivalent"
                current=evidence[key].to_numpy(dtype=bool)
                if current.any():columns.append(str(column));mask|=current
            if kind=="whitespace":
                plan=[{"operation":"Trim whitespace","columns":columns,"value":""}] if columns else []
                action="Trim whitespace";label="Trim whitespace in all affected columns"
                note="Leading and trailing spaces are removed in every affected text column. The preview shows example rows; Apply covers the full dataset."
                applied_operations=["Trim whitespace"]
            else:
                plan=([{"operation":"Trim whitespace","columns":columns,"value":""},
                       {"operation":"Lowercase labels","columns":columns,"value":""}] if columns else [])
                action="Standardize category labels";label="Standardize all flagged category columns"
                note="Trims spaces and lowercases labels across every affected column. This can merge distinct categories; review the preview and label meaning first."
                applied_operations=["Trim whitespace","Lowercase labels"]
        if not columns:
            raise ValueError("No matching values remain in the active dataset.")
    elif kind == "all":
        return preview_fix_all(frame, method=method, target=target, task=task)
    else:
        raise ValueError("Choose a supported bulk cleaning action.")

    return _build_bulk_preview(
        frame,
        plan=plan,
        columns=columns,
        mask=mask,
        title=title,
        action=action,
        label=label,
        note=note,
        applied_operations=applied_operations,
        target=target,
        task=task,
        changed_cells=changed_cells,
        fill_label=fill_label,
        bounds=bounds,
        exploratory=exploratory,
        compare_missing_only=(kind != "missing"),
    )


def _build_bulk_preview(
    frame,
    *,
    plan,
    columns,
    mask,
    title,
    action,
    label,
    note,
    applied_operations,
    target="",
    task="classification",
    changed_cells=0,
    fill_label="",
    bounds=None,
    exploratory=False,
    compare_missing_only=True,
    kind="",
    resolved_items=None,
):
    """Execute a multi-step cleaning plan in memory and assemble its review payload."""
    if not plan:
        raise ValueError("No eligible changes were found.")
    operation_label = action
    replay = json.dumps({"batch_operations": plan}, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    combined_operation = {"operation": operation_label, "columns": columns, "value": replay, "label": label}
    replay_plan = [{"operation": operation_label, "columns": columns, "value": replay}]
    proposed = Transformation(**replay_plan[0]).preview(frame)
    if proposed.empty or not len(proposed.columns):
        raise ValueError("This bulk fix would remove every row or column.")
    removed_rows = len(frame) - len(proposed)
    removed_columns = max(0, len(frame.columns) - len(proposed.columns))
    positions = np.flatnonzero(mask) if mask is not None and len(mask) == len(frame) else np.array([], dtype=int)
    aligned = removed_rows == 0
    if aligned:
        shared = [c for c in frame.columns if c in proposed.columns]
        if shared:
            equal = _equal_cells(frame[shared], proposed[shared])
            changed_cells = int((~equal).sum())
            if compare_missing_only:
                changed_positions = np.flatnonzero((~equal).any(axis=1))
                if len(changed_positions) or not len(positions):
                    positions = changed_positions
        if removed_columns and not len(positions):
            positions = np.arange(min(PREVIEW_LIMIT, len(frame)))
        after_positions = positions
    else:
        if not len(positions):
            positions = np.arange(min(PREVIEW_LIMIT, len(frame)))
        after_positions = np.arange(min(PREVIEW_LIMIT, len(proposed)))
    affected_rows = max(int(len(positions)), 1 if (removed_rows or removed_columns or changed_cells) else 0)
    summary = {
        "before_rows": len(frame), "after_rows": len(proposed),
        "before_columns": len(frame.columns), "after_columns": len(proposed.columns),
        "affected_rows": affected_rows,
        "changed_cells": changed_cells, "removed_rows": max(0, removed_rows),
        "removed_columns": removed_columns,
        "before_missing": int(frame.isna().sum().sum()), "after_missing": int(proposed.isna().sum().sum()),
        "before_duplicates": int(frame.duplicated().sum()), "after_duplicates": int(proposed.duplicated().sum()),
    }
    if fill_label:
        summary["fill_method"] = fill_label
    if bounds:
        remaining = []
        for item in bounds:
            if item["column"] not in proposed:
                continue
            series = proposed[item["column"]].replace([np.inf, -np.inf], np.nan)
            remaining.append(int(((series < item["lower"]) | (series > item["upper"])).fillna(False).sum()))
        summary["outliers_before"] = sum(item["outlier_count"] for item in bounds)
        summary["outliers_after_original_bounds"] = sum(remaining)
    receipt = cleaning_receipt(frame, proposed, summary, columns[0] if columns else "", operation_label)
    receipt["scope"] = "Bulk preview covering every currently eligible finding in the selected category."
    receipt["requires_training_fold_fit"] = exploratory
    receipt["warnings"].append(note)
    receipt["target_shift"] = target_shift(frame, proposed, target, task)
    bulk_info = {
        "title": title, "action": action, "columns": columns, "note": note,
        "applied_operations": applied_operations,
    }
    if kind:
        bulk_info["kind"] = kind
    if resolved_items:
        bulk_info["resolved_items"] = resolved_items
    return {
        "receipt": receipt, "operation": combined_operation, "operations": replay_plan,
        "column": columns[0] if columns else "",
        "before": _preview(frame, positions, [c for c in columns if c in frame]),
        "after": _preview(proposed, after_positions, [c for c in columns if c in proposed]),
        "summary": summary, "bounds": bounds or [],
        "type_changes": [{"column": str(c), "before": str(frame[c].dtype), "after": str(proposed[c].dtype)}
                         for c in frame.columns if c in proposed and frame[c].dtype != proposed[c].dtype],
        "aligned_rows": aligned,
        "after_scope": (
            "The After table shows retained rows; row positions change because duplicate, missing-answer or outlier rows were removed."
            if not aligned else "The same active row positions are shown after the proposed change."
        ),
        "caution": note + " Whole-dataset cleaning is exploratory; use training-only preprocessing for model evaluation.",
        "exploratory": exploratory,
        "note": "Preview only; no data has changed. At most 30 rows and 20 columns are displayed.",
        "bulk": bulk_info,
    }


def _collect_skewed_columns(frame, target=""):
    skewed = []
    for column in frame.select_dtypes(include="number").columns:
        if column == target or pd.api.types.is_bool_dtype(frame[column]):
            continue
        finite = frame[column].replace([np.inf, -np.inf], np.nan)
        if finite.notna().sum() > 8 and abs(finite.skew()) > 2 and finite.nunique(dropna=True) >= 2:
            skewed.append(str(column))
    return skewed


def _apply_fix_step(proposed, plan, step):
    candidate = Transformation(**step).preview(proposed)
    if candidate.empty or not len(candidate.columns):
        return proposed, False
    plan.append(step)
    return candidate, True


def preview_fix_all(frame, method="median", target="", task="classification"):
    """Build one atomic batch plan resolving all safely fixable data-quality findings."""
    _check_frame(frame)
    proposed = frame.copy(deep=True)
    plan = []
    resolved_items = []
    applied_operations = []
    touched_columns = []
    exploratory = False
    bounds = []
    initial_skewed = _collect_skewed_columns(proposed, target=target)

    # 1. Replace infinite numeric values first so downstream stats and imputation stay finite.
    inf_cols = [
        str(col) for col in proposed.select_dtypes(include="number").columns
        if not pd.api.types.is_bool_dtype(proposed[col]) and proposed[col].isin([np.inf, -np.inf]).any()
    ]
    if inf_cols:
        step = {"operation": "Replace infinity with missing", "columns": inf_cols, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Replace infinity with missing")
            resolved_items.append({"title": "Infinite numeric values", "columns": inf_cols, "fixed_by": "Replace infinity with missing"})
            touched_columns.extend(inf_cols)

    # 2. Drop non-target empty/constant columns (retaining at least one column).
    const_cols = [str(col) for col in proposed.columns if col != target and proposed[col].nunique(dropna=True) <= 1]
    if const_cols and len(proposed.columns) - len(const_cols) >= 1:
        step = {"operation": "Drop columns", "columns": const_cols, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Drop columns")
            resolved_items.append({"title": "Empty or constant column", "columns": const_cols, "fixed_by": "Drop columns"})
            touched_columns.extend(const_cols)

    # 3. Clean surrounding whitespace and case-equivalent category labels.
    ws_cols = []
    for col in proposed.columns:
        if pd.api.types.is_object_dtype(proposed[col]) or pd.api.types.is_string_dtype(proposed[col]) or isinstance(proposed[col].dtype, pd.CategoricalDtype):
            if label_masks(proposed[col])["whitespace"].any():
                ws_cols.append(str(col))
    if ws_cols:
        step = {"operation": "Trim whitespace", "columns": ws_cols, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Trim whitespace")
            resolved_items.append({"title": "Surrounding whitespace", "columns": ws_cols, "fixed_by": "Trim whitespace"})
            touched_columns.extend(ws_cols)

    equiv_cols = []
    for col in proposed.columns:
        if pd.api.types.is_object_dtype(proposed[col]) or pd.api.types.is_string_dtype(proposed[col]) or isinstance(proposed[col].dtype, pd.CategoricalDtype):
            if label_masks(proposed[col])["equivalent"].any():
                equiv_cols.append(str(col))
    if equiv_cols:
        step = {"operation": "Lowercase labels", "columns": equiv_cols, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Lowercase labels")
            resolved_items.append({"title": "Equivalent category labels", "columns": equiv_cols, "fixed_by": "Trim whitespace, Lowercase labels"})
            touched_columns.extend(equiv_cols)

    # 4. Remove exact duplicate rows before imputation/capping alters values.
    if proposed.duplicated(keep="first").any():
        step = {"operation": "Remove duplicates", "columns": [], "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Remove duplicates")
            resolved_items.append({"title": "Repeated rows", "columns": [], "fixed_by": "Remove duplicates"})

    # 5. Resolve missing values (drop missing target rows, drop all-empty features, fill remaining features).
    missing_cols = [str(col) for col in proposed.columns if proposed[col].isna().any()]
    if missing_cols:
        fixed_missing_cols = []
        if target and target in missing_cols and proposed[target].notna().any():
            step = {"operation": "Drop missing rows", "columns": [target], "value": ""}
            proposed, applied = _apply_fix_step(proposed, plan, step)
            if applied:
                applied_operations.append("Drop missing rows")
                fixed_missing_cols.append(target)
        rem_cols = [str(col) for col in proposed.columns if proposed[col].isna().any() and col != target]
        all_empty = [col for col in rem_cols if proposed[col].isna().all()]
        if all_empty and len(proposed.columns) - len(all_empty) >= 1:
            step = {"operation": "Drop columns", "columns": all_empty, "value": ""}
            proposed, applied = _apply_fix_step(proposed, plan, step)
            if applied:
                applied_operations.append("Drop columns")
                fixed_missing_cols.extend(all_empty)
        fillable = [col for col in rem_cols if col not in all_empty and col in proposed]
        numeric_method = method if method in {"median", "mean", "most_frequent"} else "median"
        num_missing = [col for col in fillable if pd.api.types.is_numeric_dtype(proposed[col]) and not pd.api.types.is_bool_dtype(proposed[col])]
        cat_missing = [col for col in fillable if col not in num_missing]
        if num_missing:
            step = {"operation": "Fill missing", "columns": num_missing, "value": json.dumps({"method": numeric_method}, allow_nan=False)}
            proposed, applied = _apply_fix_step(proposed, plan, step)
            if applied:
                applied_operations.append("Fill missing")
                fixed_missing_cols.extend(num_missing)
                exploratory = True
        if cat_missing:
            step = {"operation": "Fill missing", "columns": cat_missing, "value": json.dumps({"method": "most_frequent"}, allow_nan=False)}
            proposed, applied = _apply_fix_step(proposed, plan, step)
            if applied:
                applied_operations.append("Fill missing")
                fixed_missing_cols.extend(cat_missing)
                exploratory = True
        if fixed_missing_cols:
            dedup_missing = list(dict.fromkeys(fixed_missing_cols))
            resolved_items.append({"title": "Missing values", "columns": dedup_missing, "fixed_by": "Fill missing"})
            touched_columns.extend(dedup_missing)

    # 6. Cap non-target numeric IQR outliers and reduce remaining numeric skewness via Yeo-Johnson.
    outlier_cols = []
    for col in proposed.select_dtypes(include="number").columns:
        if col == target or pd.api.types.is_bool_dtype(proposed[col]):
            continue
        if pd.api.types.is_integer_dtype(proposed[col]) and proposed[col].dropna().map(lambda v: abs(int(v)) > 2**53).any():
            continue
        _, ev = iqr_evidence(proposed, col)
        if ev["outlier_count"]:
            outlier_cols.append(str(col))
            bounds.append(ev)
    if outlier_cols:
        step = {"operation": "Cap outliers (IQR) across columns", "columns": outlier_cols, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Cap outliers (IQR)")
            exploratory = True
            touched_columns.extend(outlier_cols)

    skew_cols = _collect_skewed_columns(proposed, target=target)
    transformed_skew = []
    for col in skew_cols:
        step = {"operation": "Transform measurement", "columns": [col], "value": json.dumps({"method": "yeo_johnson"}, allow_nan=False)}
        try:
            proposed, applied = _apply_fix_step(proposed, plan, step)
        except ValueError:
            applied = False
        if applied:
            transformed_skew.append(col)
            applied_operations.append("Transform measurement")
            exploratory = True
            touched_columns.append(col)

    post_outliers = []
    for col in transformed_skew:
        _, ev = iqr_evidence(proposed, col)
        if ev["outlier_count"]:
            post_outliers.append(col)
    if post_outliers:
        step = {"operation": "Cap outliers (IQR) across columns", "columns": post_outliers, "value": ""}
        proposed, applied = _apply_fix_step(proposed, plan, step)
        if applied:
            applied_operations.append("Cap outliers (IQR)")
            outlier_cols = list(dict.fromkeys([*outlier_cols, *post_outliers]))

    if outlier_cols:
        resolved_items.append({"title": "Potential outliers", "columns": list(dict.fromkeys(outlier_cols)), "fixed_by": "Cap outliers (IQR)"})
    remaining_skewed = set(_collect_skewed_columns(proposed, target=target))
    resolved_skew = [col for col in list(dict.fromkeys([*initial_skewed, *transformed_skew])) if col not in remaining_skewed]
    if resolved_skew:
        fixed_skew_by = "Transform measurement" if any(c in transformed_skew for c in resolved_skew) else "Cap outliers (IQR)"
        resolved_items.append({"title": "Skewed numeric distribution", "columns": resolved_skew, "fixed_by": fixed_skew_by})

    if not plan:
        raise ValueError("No automatically fixable data-quality issues remain in this dataset.")

    dedup_columns = list(dict.fromkeys(touched_columns))
    resolved_names = ", ".join(item["title"] for item in resolved_items)
    note = f"Applied safe automatic fixes together ({resolved_names})."
    mask = np.zeros(len(frame), dtype=bool)
    return _build_bulk_preview(
        frame,
        plan=plan,
        columns=dedup_columns,
        mask=mask,
        title="All fixable findings",
        action="Fix all data issues",
        label="Fix all data-quality issues",
        note=note,
        applied_operations=list(dict.fromkeys(applied_operations)),
        target=target,
        task=task,
        bounds=bounds,
        exploratory=exploratory,
        compare_missing_only=False,
        kind="all",
        resolved_items=resolved_items,
    )


def cleaning_receipt(before, after, summary, column, operation):
    """Measured tradeoffs, never a quality score or a model-performance claim."""
    warnings = []
    introduced = max(0, summary['after_duplicates'] - summary['before_duplicates'])
    if introduced:
        warnings.append(f'{introduced} additional duplicate rows appear after this change. Review before applying.')
    if summary['removed_rows']:
        warnings.append(f"{summary['removed_rows']} rows will be removed. Missing counts can improve simply because data was discarded.")
    fields = []
    if column in before.columns:
        renamed = operation == 'Rename column'
        destination = next((c for c in after.columns if c not in before.columns), None) if renamed else column
        if destination in after.columns:
            first, last = int(before[column].nunique(dropna=True)), int(after[destination].nunique(dropna=True))
            fields.append({'column': str(column), 'after_column': str(destination),
                           'distinct_before': first, 'distinct_after': last})
            if last < first:
                warnings.append(f'{column}: distinct values decrease from {first} to {last}. Check that this loss of detail is intended.')
    learned = operation in EXPLORATORY_OPERATIONS
    if learned:
        warnings.append('This whole-data change is exploratory. Undo before evaluation and use training-fold preprocessing instead.')
    return {'schema_version': 1, 'status': 'preview_only', 'operation': operation,
            'rows_retained_percent': round(100 * len(after) / len(before), 2) if len(before) else None,
            'missing_cells_delta': summary['after_missing'] - summary['before_missing'],
            'duplicate_rows_delta': summary['after_duplicates'] - summary['before_duplicates'],
            'additional_duplicates': introduced, 'removed_rows': summary['removed_rows'],
            'removed_columns': summary['removed_columns'], 'column_evidence': fields,
            'requires_training_fold_fit': learned, 'warnings': warnings,
            'interpretation': 'Measured data changes only. Fewer missing values or fewer outliers do not establish better predictions. No model was fitted.',
            'scope': 'Current exploratory cleaning preview; distinct-value evidence covers the selected column only. No data has been applied.'}


def target_shift(before, after, target, task='classification', after_target=None):
    """An explicit selected outcome only; never guess label meaning or model quality."""
    if not target or target not in before:
        return {'status':'choose_target','note':'Select an outcome in Train & compare to inspect label balance during cleaning.'}
    after_target = target if after_target is None else after_target
    if after_target not in after:
        return {'status':'removed','target':target,'note':'This change removes the selected outcome column.'}
    context = {'target': target, 'after_target': after_target}
    if task=='regression':
        def stats(series):
            s=pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan)
            return {'finite':int(s.notna().sum()),'missing_or_nonfinite':int(s.isna().sum()),
                    'mean':_number(s.mean()),'median':_number(s.median()),'min':_number(s.min()),'max':_number(s.max())}
        return {'status':'numeric',**context,'before':stats(before[target]),'after':stats(after[after_target]),
                'note':'Numeric outcome distribution before and after cleaning. Finite values only; changes are not proof of model improvement.'}
    if before[target].nunique(dropna=True)>30 or after[after_target].nunique(dropna=True)>30:
        return {'status':'not_categorical',**context,'note':'Class-share analysis is limited to outcomes with at most 30 observed values; numeric outcomes need separate distribution review.'}
    def counts(s):
        result={}
        for v,n in s.value_counts(dropna=False).items():
            key=('missing','Missing') if pd.isna(v) else (type(v).__name__,str(v))
            result[key]=result.get(key,0)+int(n)
        return result
    a,b=counts(before[target]),counts(after[after_target]);rows=[];removed=[]
    for kind,label in dict.fromkeys([*a,*b]):
        x,y=a.get((kind,label),0),b.get((kind,label),0)
        delta=(y/len(after)-x/len(before))*100 if len(after) and len(before) else None
        rows.append({'label':label,'type':kind,'before':x,'after':y,'share_change_pp':delta})
        if kind!='missing' and x and not y:removed.append(label)
    return {'status':'ready',**context,'rows':rows,'removed_classes':removed,
            'max_share_change_pp':max((abs(r['share_change_pp']) for r in rows if r['share_change_pp'] is not None),default=None),
            'note':'Observed outcome proportions, including missing labels. A shift is evidence of changed sample composition, not proof of bias or better predictions.'}
