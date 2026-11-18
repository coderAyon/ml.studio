"""Small, copy-safe data-preparation helpers for the local Python notebook."""
from __future__ import annotations

import ast
import difflib

import numpy as np
import pandas as pd


class CodeCommandError(ValueError):
    """A notebook-friendly input error with a clear next step."""

    def __init__(self, message, corrected_source=None):
        super().__init__(message)
        self.corrected_source = corrected_source


class CodeCommands:
    """DataFrame transformations used as ``ml.command(data, ...)`` in Code Lab.

    Every transformation returns a copy. Users must assign the result, for
    example ``df = ml.fill_missing(df, 'age', strategy='median')``.
    """

    def __init__(self):
        self._active_source = None

    def set_active_source(self, source):
        """Keep only the current cell source while returning command errors."""
        self._active_source = source if isinstance(source, str) else None

    @staticmethod
    def _is_numeric(series):
        return pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype)

    def help(self, command: str | None = None) -> str:
        """Show the available command syntax and practical examples."""
        examples = {
            "drop_column": "df = ml.drop_column(df, 'customer_id')",
            "keep_columns": "df = ml.keep_columns(df, ['age', 'income', 'target'])",
            "fill_missing": "df = ml.fill_missing(df, 'age', strategy='median')  # mean, median, mode, constant, auto",
            "drop_missing_rows": "df = ml.drop_missing_rows(df, columns=['age'])",
            "replace_values": "df = ml.replace_values(df, 'city', 'NYC', 'New York')",
            "map_values": "df = ml.map_values(df, 'RainTomorrow', {'No': 0, 'Yes': 1})  # unmatched labels raise an error",
            "rename_column": "df = ml.rename_column(df, 'old_name', 'new_name')",
            "remove_duplicates": "df = ml.remove_duplicates(df)",
            "normalize": "df = ml.normalize(df, ['age', 'income'], method='standard')  # minmax, standard, robust",
            "convert_type": "df = ml.convert_type(df, 'age', 'numeric')  # numeric, integer, string, category, datetime, boolean",
            "one_hot_encode": "df = ml.one_hot_encode(df, 'city')",
            "cap_outliers": "df = ml.cap_outliers(df, ['income'])  # IQR limits",
            "drop_outliers": "df = ml.drop_outliers(df, ['income'])  # removes rows outside IQR limits",
            "log_transform": "df = ml.log_transform(df, 'income')  # uses log1p; values must be non-negative",
        }
        if command is not None:
            if command not in examples:
                match = difflib.get_close_matches(command, examples, n=1, cutoff=0.55)
                hint = f" Did you mean `{match[0]}`?" if match else ""
                raise CodeCommandError(f"Unknown ML command `{command}`.{hint} Run `ml.help()` to see the available commands.")
            return examples[command]
        return "ML data commands (assign each returned result):\n" + "\n".join(examples.values())

    @staticmethod
    def _frame(data):
        if not isinstance(data, pd.DataFrame):
            raise CodeCommandError("This command needs a pandas DataFrame. Load a CSV first, then pass its `df` variable.")
        return data

    def _columns(self, data, columns=None):
        if columns is None:
            result = list(data.columns)
        elif isinstance(columns, (str, int, float)):
            result = [columns]
        else:
            try:
                result = list(columns)
            except TypeError as exc:
                raise CodeCommandError("Choose a column name or a list of column names.") from exc
        if not result:
            raise CodeCommandError("Choose at least one column.")
        missing = [column for column in result if column not in data.columns]
        if missing:
            names = [str(name) for name in data.columns]
            examples = []
            correction = None
            for column in missing[:3]:
                match = difflib.get_close_matches(str(column), names, n=1, cutoff=0.55)
                examples.append(f"`{column}`" + (f" — did you mean `{match[0]}`?" if match else " was not found"))
                if match and correction is None:
                    correction = self._corrected_literal(str(column), match[0])
            available = ", ".join(f"`{name}`" for name in names[:12])
            if len(names) > 12:
                available += f", and {len(names) - 12} more"
            raise CodeCommandError(f"Column not found: {'; '.join(examples)} Available columns: {available}.", correction)
        if len(set(result)) != len(result):
            raise CodeCommandError("A column was selected more than once. Use each column once.")
        return result

    def _choice(self, value, choices, label):
        if value in choices:
            return value
        match = difflib.get_close_matches(str(value), list(choices), n=1, cutoff=0.5)
        hint = f" Did you mean `{match[0]}`?" if match else ""
        allowed = ", ".join(f"`{choice}`" for choice in choices)
        correction = self._corrected_literal(str(value), match[0]) if match else None
        raise CodeCommandError(f"Unknown {label} `{value}`.{hint} Choose {allowed}.", correction)

    def drop_column(self, data, columns):
        """Drop one or more columns from a returned copy of a DataFrame."""
        frame = self._frame(data)
        selected = self._columns(frame, columns)
        return frame.drop(columns=selected).copy()

    def keep_columns(self, data, columns):
        """Keep the named columns, preserving the requested order."""
        frame = self._frame(data)
        selected = self._columns(frame, columns)
        return frame.loc[:, selected].copy()

    def fill_missing(self, data, columns=None, strategy="auto", value=None):
        """Fill missing entries with mean, median, mode, a constant, or auto."""
        frame = self._frame(data)
        selected = self._columns(frame, columns)
        strategy = self._choice(strategy, ("auto", "mean", "median", "mode", "constant"), "fill strategy")
        result = frame.copy()
        for column in selected:
            series = result[column]
            method = strategy
            if method == "auto":
                method = "median" if self._is_numeric(series) else "mode"
            if method == "constant":
                if value is None:
                    raise CodeCommandError("Constant filling needs `value=...`, for example `value=0` or `value='Unknown'`.")
                fill = value
            elif method == "mode":
                modes = series.mode(dropna=True)
                if modes.empty:
                    raise CodeCommandError(f"`{column}` has no non-missing value to use as its mode. Choose `strategy='constant'` and supply `value=...`.")
                fill = modes.iloc[0]
            else:
                if not self._is_numeric(series):
                    raise CodeCommandError(f"`strategy='{method}'` needs a numeric column; `{column}` is {series.dtype}. Use `mode`, `constant`, or `auto`.")
                fill = getattr(series, method)()
                if pd.isna(fill):
                    raise CodeCommandError(f"`{column}` has no usable numeric values. Supply a constant with `strategy='constant', value=...`.")
            result[column] = series.fillna(fill)
        return result

    def drop_missing_rows(self, data, columns=None):
        """Remove rows missing values in the selected columns."""
        frame = self._frame(data)
        selected = self._columns(frame, columns)
        return frame.dropna(subset=selected).copy()

    def replace_values(self, data, column, old, new):
        """Replace exact values in a column and return a copy."""
        frame = self._frame(data)
        self._columns(frame, column)
        result = frame.copy()
        result[column] = result[column].replace(old, new)
        return result

    def map_values(self, data, column, mapping, unmatched="error"):
        """Map category labels while preserving missing values and returning a copy.

        Unknown labels raise by default so encoding cannot silently discard an
        unexpected category. ``unmatched`` may explicitly be ``"keep"`` or
        ``"missing"`` when that behavior is intended.
        """
        frame = self._frame(data)
        self._columns(frame, column)
        if not isinstance(mapping, dict) or not mapping:
            raise CodeCommandError("`mapping` must be a non-empty dictionary, for example `{'No': 0, 'Yes': 1}`.")
        for label in mapping:
            if not pd.api.types.is_scalar(label) or pd.isna(label):
                raise CodeCommandError("Mapping keys must be non-missing category labels.")
            try:
                hash(label)
            except TypeError as exc:
                raise CodeCommandError("Mapping keys must be hashable category labels such as strings or numbers.") from exc
        unmatched = self._choice(unmatched, ("error", "keep", "missing"), "unmatched-label policy")
        series = frame[column]
        unknown = []
        for value in series:
            if not pd.api.types.is_scalar(value):
                raise CodeCommandError(f"`{column}` contains a non-scalar value that cannot be mapped as a category.")
            if pd.isna(value):
                continue
            try:
                exists = value in mapping
            except TypeError as exc:
                raise CodeCommandError(f"A value in `{column}` cannot be matched against the mapping keys.") from exc
            if not exists and value not in unknown:
                unknown.append(value)
        if unknown and unmatched == "error":
            shown = ", ".join(repr(value) for value in unknown[:10])
            more = f", and {len(unknown) - 10} more" if len(unknown) > 10 else ""
            labels = ", ".join(repr(label) for label in list(mapping)[:10])
            raise CodeCommandError(
                f"Unmapped values in `{column}`: {shown}{more}. Add these labels to `mapping` "
                f"(currently {labels}) or explicitly use `unmatched='keep'` or `unmatched='missing'`."
            )
        mapped = []
        for value in series:
            if pd.isna(value):
                mapped.append(value)
            elif value in mapping:
                mapped.append(mapping[value])
            elif unmatched == "keep":
                mapped.append(value)
            else:
                mapped.append(np.nan)
        result = frame.copy()
        result[column] = mapped
        return result

    def rename_column(self, data, old, new):
        """Rename one column after checking that the name will be unique."""
        frame = self._frame(data)
        self._columns(frame, old)
        if not isinstance(new, str) or not new.strip():
            raise CodeCommandError("Choose a non-empty new column name.")
        if new in frame.columns and new != old:
            raise CodeCommandError(f"`{new}` already exists. Choose a different new column name.")
        return frame.rename(columns={old: new.strip()}).copy()

    def remove_duplicates(self, data, keep="first", columns=None):
        """Remove duplicate rows, optionally comparing selected columns."""
        frame = self._frame(data)
        if keep not in ("first", "last", False):
            raise CodeCommandError("`keep` must be `first`, `last`, or `False`.")
        selected = self._columns(frame, columns) if columns is not None else None
        return frame.drop_duplicates(subset=selected, keep=keep).copy()

    def normalize(self, data, columns=None, method="minmax"):
        """Scale numeric columns using min-max, standard, or robust scaling."""
        frame = self._frame(data)
        if columns is None:
            selected = list(frame.select_dtypes(include="number").columns)
            if not selected:
                raise CodeCommandError("No numeric columns were found. Select numeric columns or convert a column first.")
        else:
            selected = self._columns(frame, columns)
        method = self._choice(method, ("minmax", "standard", "robust"), "scaling method")
        result = frame.copy()
        for column in selected:
            values = result[column]
            if not self._is_numeric(values):
                raise CodeCommandError(f"Cannot scale `{column}` ({values.dtype}). Choose a numeric column or convert it first.")
            numeric = pd.to_numeric(values, errors="coerce").astype(float)
            if method == "minmax":
                low, high = numeric.min(), numeric.max()
                divisor = high - low
                result[column] = (numeric - low) / (divisor if pd.notna(divisor) and divisor != 0 else 1)
            elif method == "standard":
                mean, deviation = numeric.mean(), numeric.std(ddof=0)
                result[column] = (numeric - mean) / (deviation if pd.notna(deviation) and deviation != 0 else 1)
            else:
                median = numeric.median()
                spread = numeric.quantile(0.75) - numeric.quantile(0.25)
                result[column] = (numeric - median) / (spread if pd.notna(spread) and spread != 0 else 1)
        return result

    def convert_type(self, data, column, data_type):
        """Convert a column to numeric, integer, string, category, datetime, or boolean."""
        frame = self._frame(data)
        self._columns(frame, column)
        data_type = self._choice(data_type, ("numeric", "integer", "string", "category", "datetime", "boolean"), "data type")
        result = frame.copy()
        series = result[column]
        try:
            if data_type == "numeric":
                result[column] = pd.to_numeric(series, errors="raise")
            elif data_type == "integer":
                numeric = pd.to_numeric(series, errors="raise")
                populated = numeric.dropna()
                if ((populated % 1) != 0).any():
                    raise CodeCommandError(f"`{column}` contains decimal values. Use `numeric` or fix those values before converting to integer.")
                result[column] = numeric.astype("Int64")
            elif data_type == "string":
                result[column] = series.astype("string")
            elif data_type == "category":
                result[column] = series.astype("category")
            elif data_type == "datetime":
                result[column] = pd.to_datetime(series, errors="raise")
            else:
                result[column] = series.astype("boolean")
        except (TypeError, ValueError) as exc:
            if isinstance(exc, CodeCommandError):
                raise
            raise CodeCommandError(f"Could not convert `{column}` to {data_type}: {exc}. Check its values or choose another type.") from exc
        return result

    def one_hot_encode(self, data, columns=None, drop_first=False):
        """Create numeric indicator columns for selected categorical columns."""
        frame = self._frame(data)
        selected = self._columns(frame, columns) if columns is not None else list(frame.select_dtypes(include=["object", "string", "category", "bool"]).columns)
        if not selected:
            raise CodeCommandError("Choose at least one categorical column to encode.")
        non_category = [column for column in selected if not (
            pd.api.types.is_object_dtype(frame[column].dtype)
            or pd.api.types.is_string_dtype(frame[column].dtype)
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(frame[column].dtype)
        )]
        if non_category:
            raise CodeCommandError(f"Choose text, category, or boolean columns for one-hot encoding. Unsupported columns: {', '.join(map(str, non_category))}.")
        return pd.get_dummies(frame.copy(), columns=selected, drop_first=bool(drop_first), dtype=int)

    def cap_outliers(self, data, columns=None, factor=1.5):
        """Cap numeric values at 1.5×IQR bounds (or a supplied positive factor)."""
        frame = self._frame(data)
        selected = list(frame.select_dtypes(include="number").columns) if columns is None else self._columns(frame, columns)
        if not selected:
            raise CodeCommandError("No numeric columns were found. Choose a numeric column first.")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or factor <= 0:
            raise CodeCommandError("IQR `factor` must be a positive number, for example `factor=1.5`.")
        result = frame.copy()
        for column in selected:
            values = result[column]
            if not self._is_numeric(values):
                raise CodeCommandError(f"Cannot cap outliers in `{column}` ({values.dtype}). Choose a numeric column.")
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            spread = q3 - q1
            result[column] = values.clip(lower=q1 - factor * spread, upper=q3 + factor * spread)
        return result

    def drop_outliers(self, data, columns=None, factor=1.5):
        """Remove rows outside the selected columns' IQR bounds."""
        frame = self._frame(data)
        selected = list(frame.select_dtypes(include="number").columns) if columns is None else self._columns(frame, columns)
        if not selected:
            raise CodeCommandError("No numeric columns were found. Choose a numeric column first.")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or factor <= 0:
            raise CodeCommandError("IQR `factor` must be a positive number, for example `factor=1.5`.")
        keep = pd.Series(True, index=frame.index)
        for column in selected:
            values = frame[column]
            if not self._is_numeric(values):
                raise CodeCommandError(f"Cannot detect IQR outliers in `{column}` ({values.dtype}). Choose a numeric column.")
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            spread = q3 - q1
            keep &= values.between(q1 - factor * spread, q3 + factor * spread) | values.isna()
        return frame.loc[keep].copy()

    def log_transform(self, data, columns):
        """Apply log1p to non-negative numeric columns."""
        frame = self._frame(data)
        selected = self._columns(frame, columns)
        result = frame.copy()
        for column in selected:
            values = result[column]
            if not self._is_numeric(values):
                raise CodeCommandError(f"Cannot log-transform `{column}` ({values.dtype}). Choose a numeric column.")
            if (values.dropna() < 0).any():
                raise CodeCommandError(f"`{column}` contains negative values. `log1p` requires non-negative values; review or transform the negatives first.")
            result[column] = np.log1p(values)
        return result
    def _corrected_literal(self, incorrect, correct):
        source = self._active_source
        if source is None:
            return None
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None
        lines = source.splitlines(keepends=True)
        for call in ast.walk(tree):
            function = call.func if isinstance(call, ast.Call) else None
            if not (isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name)
                    and function.value.id == "ml"):
                continue
            arguments = [*call.args, *(item.value for item in call.keywords)]
            for argument in arguments:
                if not (isinstance(argument, ast.Constant) and isinstance(argument.value, str)
                        and argument.value == incorrect):
                    continue
                start_line, start_byte = argument.lineno - 1, argument.col_offset
                end_line, end_byte = argument.end_lineno - 1, argument.end_col_offset
                if start_line != end_line:
                    return None
                line = lines[start_line]
                encoded = line.encode("utf-8")
                start = len(encoded[:start_byte].decode("utf-8", errors="ignore"))
                end = len(encoded[:end_byte].decode("utf-8", errors="ignore"))
                lines[start_line] = line[:start] + repr(correct) + line[end:]
                return "".join(lines)
        return None
