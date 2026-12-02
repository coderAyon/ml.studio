"""Shared positional label masks and cleaning detectors for text and mixed columns."""
import math
import re
import numpy as np
import pandas as pd

MISSING_PLACEHOLDERS = frozenset({
    "", "na", "n/a", "nan", "null", "none", "nil", "?", "-", "--", "missing", "unknown",
})
_DATE_LIKE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?:$|[ T]\d{1,2}:\d{2})"
)
_STRICT_NUMBER_RE = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$|^[-+]?\.\d+$")
_EXTRACT_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")
_CURRENCY_RE = re.compile(r"[$€£¥₹৳%]")
_PURE_NUMBER_TEXT_RE = re.compile(r"^[-+]?(?:\d+(?:\.\d+)?|\.\d+)$")


def label_masks(series):
    values = series.astype('string')
    present = values.notna()
    normalized = values.str.strip().str.lower()
    counts = pd.DataFrame({'key': normalized, 'value': values}).dropna().groupby('key')['value'].nunique()
    ambiguous = counts[counts > 1].index
    return {
        'mixed_numeric': (present & pd.to_numeric(values, errors='coerce').isna()).to_numpy(dtype=bool),
        'equivalent': normalized.isin(ambiguous).to_numpy(dtype=bool),
        'whitespace': np.array([isinstance(v, str) and v != v.strip() for v in series], dtype=bool),
    }


def _is_text_like(series):
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def is_date_like_series(series):
    """Return True when most non-missing entries match common calendar date formats."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not _is_text_like(series):
        return False
    sample = series.dropna().astype(str).str.strip().head(50)
    if sample.empty:
        return False
    return float(sample.str.match(_DATE_LIKE_RE).mean()) >= 0.5


def _parse_single_number(value, mode="extract"):
    if value is None or pd.isna(value) or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = " ".join(str(value).split())
    if text.casefold() in MISSING_PLACEHOLDERS or _DATE_LIKE_RE.match(text):
        return None
    stripped = _CURRENCY_RE.sub("", text).strip()
    if _STRICT_NUMBER_RE.match(stripped):
        try:
            number = float(stripped.replace(",", ""))
            return number if math.isfinite(number) else None
        except ValueError:
            return None
    if mode == "extract":
        match = _EXTRACT_NUMBER_RE.search(text)
        if match:
            try:
                number = float(match.group(0).replace(",", ""))
                return number if math.isfinite(number) else None
            except ValueError:
                return None
    return None


def parse_mixed_numeric(series, mode="extract"):
    """Parse numeric values from mixed int/float/text columns without raising on text."""
    if mode not in {"extract", "coerce"}:
        raise ValueError("Choose 'extract' or 'coerce' for mixed numeric cleaning.")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.copy()
    parsed = [_parse_single_number(val, mode=mode) for val in series]
    finite = [v for v in parsed if v is not None]
    if not finite:
        raise ValueError(f"Column '{series.name}' has no parseable numeric values.")
    all_int = all(float(v).is_integer() and abs(v) <= 2**53 - 1 for v in finite)
    has_missing = len(finite) < len(parsed)
    if all_int and not has_missing:
        return pd.Series([int(v) for v in parsed], index=series.index, dtype="int64", name=series.name)
    values = [np.nan if v is None else float(v) for v in parsed]
    return pd.Series(values, index=series.index, dtype="float64", name=series.name)


def standardize_text_series(series, case="title", trim=True, clear_missing_tokens=False, clear_numbers=False):
    """Normalize text spacing, case, placeholder tokens, or stray numbers safely."""
    if case not in {"title", "lower", "upper", "keep"}:
        raise ValueError("Choose title, lower, upper, or keep for text casing.")

    def _convert(value):
        if value is None or pd.isna(value):
            return np.nan if (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype)) else pd.NA
        text = str(value)
        if trim:
            text = " ".join(text.split())
        lowered = text.strip().casefold()
        if clear_missing_tokens and lowered in MISSING_PLACEHOLDERS:
            return np.nan if (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype)) else pd.NA
        if clear_numbers and (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) or _PURE_NUMBER_TEXT_RE.match(text.strip())):
            return np.nan if (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype)) else pd.NA
        if case == "title":
            return text.title()
        if case == "lower":
            return text.lower()
        if case == "upper":
            return text.upper()
        return text

    source = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    return source.map(_convert)


def inspect_smart_clean(frame, *, missing_cells=None, duplicate_rows=None):
    """Inspect dataset quickly for Smart Clean: missing, duplicates, mixed int+text, and text case issues."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return {
            "missing_cells": 0, "placeholder_cells": 0, "duplicate_rows": 0,
            "mixed_numeric": [], "stray_text_numbers": [], "text_case": [],
        }

    mixed_numeric = []
    stray_text_numbers = []
    text_case = []
    placeholder_cells = 0

    for col in frame.columns:
        series = frame[col]
        col_name = str(col)
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            continue
        if is_date_like_series(series):
            continue
        if not _is_text_like(series):
            continue

        non_na = series.dropna()
        if non_na.empty:
            continue
        raw_values = non_na.head(4000).tolist()
        strict_count = 0
        extract_count = 0
        placeholder_count = 0
        text_count = 0
        mixed_samples = []
        stray_num_samples = []

        for val in raw_values:
            if isinstance(val, (bool, np.bool_)):
                text_count += 1
                continue
            if isinstance(val, (int, np.integer, float, np.floating)):
                if math.isfinite(float(val)):
                    strict_count += 1
                    if len(stray_num_samples) < 4:
                        stray_num_samples.append(str(val))
                else:
                    placeholder_count += 1
                continue
            text = " ".join(str(val).split())
            if text.casefold() in MISSING_PLACEHOLDERS:
                placeholder_count += 1
                if len(mixed_samples) < 4:
                    mixed_samples.append(str(val))
                continue
            if _STRICT_NUMBER_RE.match(_CURRENCY_RE.sub("", text).strip()):
                strict_count += 1
                if _PURE_NUMBER_TEXT_RE.match(text) and len(stray_num_samples) < 4:
                    stray_num_samples.append(text)
            elif _parse_single_number(val, mode="extract") is not None:
                extract_count += 1
                if len(mixed_samples) < 4:
                    mixed_samples.append(str(val))
            else:
                text_count += 1
                if len(mixed_samples) < 4:
                    mixed_samples.append(str(val))

        placeholder_cells += placeholder_count
        numeric_total = strict_count + extract_count
        observed = max(1, len(raw_values) - placeholder_count)

        if numeric_total >= 1 and (numeric_total / observed >= 0.45) and (text_count > 0 or extract_count > 0 or placeholder_count > 0 or strict_count == len(raw_values)):
            # Skip already-pure numeric strings unless they actually contain stray text, units/currency, or placeholders
            has_mixed_elements = text_count > 0 or extract_count > 0 or placeholder_count > 0 or any(
                not _PURE_NUMBER_TEXT_RE.match(str(v).strip()) for v in raw_values[:100] if not isinstance(v, (int, float, np.integer, np.floating))
            )
            if has_mixed_elements or pd.api.types.is_object_dtype(series):
                mixed_numeric.append({
                    "column": col_name,
                    "numeric_count": int(numeric_total),
                    "text_count": int(text_count),
                    "extract_count": int(extract_count),
                    "placeholder_count": int(placeholder_count),
                    "samples": mixed_samples[:4],
                })
                continue

        if numeric_total >= 1 and text_count > numeric_total:
            stray_text_numbers.append({
                "column": col_name,
                "number_count": int(numeric_total),
                "text_count": int(text_count),
                "samples": stray_num_samples[:4],
            })

        # Check text whitespace and inconsistent case
        strings = [str(v) for v in raw_values if isinstance(v, str)]
        if strings:
            ws_count = sum(1 for s in strings if s != " ".join(s.split()))
            lowered = [" ".join(s.split()).lower() for s in strings]
            norm_map = {}
            for s, key in zip(strings, lowered):
                norm_map.setdefault(key, set()).add(s)
            equiv_count = sum(len(variants) > 1 for variants in norm_map.values())
            not_title = sum(1 for s in strings if " ".join(s.split()) != " ".join(s.split()).title())
            mixed_case = (equiv_count > 0) or (not_title > 0 and not_title < len(strings)) or (
                any(s.isupper() for s in strings if any(ch.isalpha() for ch in s))
                or any(s == s.lower() and any(ch.isalpha() for ch in s) for s in strings)
            )
            if ws_count > 0 or equiv_count > 0 or mixed_case:
                case_samples = []
                for s in strings:
                    cleaned = " ".join(s.split())
                    if cleaned not in case_samples and (s != cleaned or cleaned != cleaned.title() or len(norm_map.get(cleaned.lower(), set())) > 1):
                        case_samples.append(s)
                    if len(case_samples) >= 4:
                        break
                text_case.append({
                    "column": col_name,
                    "whitespace_count": int(ws_count),
                    "equivalent_groups": int(equiv_count),
                    "samples": case_samples or strings[:3],
                })

    total_missing = int(frame.isna().sum().sum()) if missing_cells is None else int(missing_cells)
    total_dups = int(frame.duplicated(keep="first").sum()) if duplicate_rows is None else int(duplicate_rows)
    return {
        "missing_cells": total_missing,
        "placeholder_cells": int(placeholder_cells),
        "duplicate_rows": total_dups,
        "mixed_numeric": mixed_numeric,
        "stray_text_numbers": stray_text_numbers,
        "text_case": text_case,
    }
