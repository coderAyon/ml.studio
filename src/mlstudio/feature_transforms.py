"""Column transformations shared by dataset recipes and replay."""
import operator

import numpy as np
import pandas as pd

FEATURE_TRANSFORMS = frozenset({
    "Transform measurement", "Encode category", "Calculate feature", "Extract date part",
})


def _measurement(series):
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"Choose a numeric input instead of {series.name!r}.")
    if pd.api.types.is_integer_dtype(series) and (series.gt(2**53) | series.lt(-2**53)).any():
        raise ValueError("Large integer identifiers would lose precision.")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Replace infinite values first.")
    return values


def transform_feature(frame, operation, column, settings):
    series = frame[column]
    method = settings.get("method")
    destination = column
    if operation == "Transform measurement":
        values = _measurement(series)
        observed = ~np.isnan(values)
        if method in {"sqrt", "log"}:
            if (values[observed] < 0).any() or method == "log" and (values[observed] == 0).any():
                raise ValueError("Log requires positive values. Square root requires nonnegative values.")
            output = np.log(values) if method == "log" else np.sqrt(values)
        elif method == "rank":
            output = series.rank(method="average", pct=True)
        elif method == "yeo_johnson":
            from sklearn.preprocessing import PowerTransformer
            if np.unique(values[observed]).size < 2:
                raise ValueError("Power transformation needs two distinct observed values.")
            output = np.asarray(PowerTransformer().fit_transform(values.reshape(-1, 1)), dtype=float).ravel()
        else:
            raise ValueError("Choose a measurement transformation.")
    elif operation == "Encode category":
        # Use deterministic label ordering for ordinal encoding and retain missing cells.
        if series.nunique() > 5000:
            raise ValueError("Choose a categorical column with at most 5,000 distinct labels.")
        labels = series.astype("string")
        if labels.nunique() != series.nunique():
            raise ValueError("Some distinct values have the same text label.")
        counts = labels.value_counts()
        if method == "ordinal":
            mapping = {label: rank for rank, label in enumerate(sorted(counts.index))}
        elif method == "frequency":
            mapping = (counts / counts.sum()).to_dict()
        else:
            raise ValueError("Choose ordinal or frequency encoding.")
        output = labels.map(mapping)
    else:
        destination = settings.get("name", "")
        if not isinstance(destination, str) or not destination.strip() or destination in frame:
            raise ValueError("Enter a new, unique column name.")
        if operation == "Calculate feature":
            operators = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
            compute, other = operators.get(settings.get("operator")), settings.get("other")
            if compute is None or not isinstance(other, str) or other not in frame:
                raise ValueError("Choose an operator and a second input column.")
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                output = compute(_measurement(series), _measurement(frame[other]))
            if np.isinf(output).any():
                raise ValueError("The calculation produced an infinite result. Review zero divisors or large values.")
        else:
            part = settings.get("part")
            if part not in {"year", "month", "day", "weekday", "hour"}:
                raise ValueError("Choose a date part.")
            if pd.api.types.is_numeric_dtype(series):
                raise ValueError("Choose a date or a text column containing dates.")
            output = getattr(pd.to_datetime(series, format="mixed", errors="raise", utc=True).dt, part)
    result = frame.copy(deep=False)
    result[destination] = output
    return result
