"""Deterministic evidence-based quality findings; never modifies data."""
from dataclasses import asdict, dataclass, field
import pandas as pd
from .jobs import checkpoint
import numpy as np
from .quality_rules import is_date_like_series, label_masks


@dataclass
class Issue:
    id: str
    title: str
    severity: str
    status: str
    columns: list[str]
    count: int
    method: str
    explanation: str
    recommendation: str
    risk: str
    evidence: list = field(default_factory=list)


def analyze(frame: pd.DataFrame) -> list[Issue]:
    issues = []

    def add(title, severity, status, columns, count, method, explanation, recommendation, risk, evidence=None):
        issues.append(Issue(str(len(issues) + 1), title, severity, status, columns, int(count), method, explanation, recommendation, risk, evidence or []))

    n = len(frame)
    duplicate_headers = frame.attrs.get("duplicate_headers", [])
    if duplicate_headers:
        add("Duplicate source column names", "High", "Confirmed Issue", duplicate_headers, len(duplicate_headers), "Original CSV header equality", "Pandas disambiguates repeated names with suffixes. Review their meaning.", "Rename columns in the source or review the inferred schema.", "Confusing columns can lead to incorrect feature selection.", duplicate_headers)
    if len(frame.columns) >= n:
        add("Many features relative to rows", "Medium", "Recommendation", [], len(frame.columns), "Feature count >= row count", "Flexible models may overfit this dataset.", "Use regularization and validate with training-fold feature selection.", "Selecting features on all rows introduces leakage.")
    duplicates = frame.duplicated()
    if duplicates.any():
        add("Repeated rows", "Medium", "Potential Issue", list(frame.columns), duplicates.sum(), "Exact row equality", "Repeated records may be legitimate observations.", "Inspect records before removing duplicates.", "Removal can discard valid repeated observations.", frame.index[duplicates].tolist()[:10])
    if n < 100:
        add("Small dataset", "Medium", "Recommendation", [], n, "Row count < 100", "Validation estimates may have high variance.", "Use appropriate cross-validation and report uncertainty.", "Too many folds can leave insufficient class samples.")
    for column in frame:
        checkpoint()
        s = frame[column]
        missing = int(s.isna().sum())
        if missing:
            add("Missing values", "High" if missing/n > .5 else "Medium", "Confirmed Issue", [column], missing, "isna", f"{missing/n:.1%} of this column is missing.", "Review median or most-frequent imputation inside the training pipeline.", "No imputation strategy suits every dataset; whole-data imputation can leak validation information.", frame.index[s.isna()].tolist()[:10])
        unique = s.nunique()
        if unique <= 1:
            add("Empty or constant column", "Low", "Confirmed Issue", [column], n, "Distinct nonmissing values <= 1", "This column contains no observed variation.", "Consider excluding it after review.", "A constant may have domain significance.")
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            nonfinite=s.isin([float("inf"),float("-inf")])
            if nonfinite.any():
                add("Infinite numeric values", "High", "Confirmed Issue", [column], nonfinite.sum(), "Positive or negative infinity", "Some numeric entries are infinite and cannot be used directly by the training pipeline.", "Review these rows. Preview replacing infinity with missing, then let training handle missing values inside its split.", "Infinity may carry domain meaning; review the original values before changing them.", frame.index[nonfinite].tolist()[:10])
                s=s.replace([float("inf"),float("-inf")],float("nan"))
            q1, q3 = s.quantile([.25, .75])
            iqr = q3-q1
            mask = (s < q1-1.5*iqr) | (s > q3+1.5*iqr)
            if mask.any():
                add("Potential outliers", "Low", "Potential Issue", [column], mask.sum(), "1.5 × IQR fences", "Extreme observations are not necessarily errors.", "Review a box plot and original records.", "Deleting extremes can bias the data.", s[mask].head(8).tolist())
            if s.notna().sum() > 8 and abs(s.skew()) > 2:
                add("Skewed numeric distribution", "Low", "Recommendation", [column], s.notna().sum(), "Absolute sample skewness > 2", "A long-tailed distribution can affect some estimators.", "Review the histogram; consider robust scaling or a domain-appropriate transform.", "Transforms alter interpretation and must be fitted within training folds.")
        else:
            strings = s.dropna().astype(str)
            masks = label_masks(strings)
            whitespace = masks['whitespace']
            invalid = masks['mixed_numeric']
            numeric_fraction = 1 - int(invalid.sum()) / len(strings) if len(strings) else 0
            valid_count = int((~invalid).sum())
            if ((.8 <= numeric_fraction < 1) or (.5 <= numeric_fraction < 1 and valid_count >= 2)) and not is_date_like_series(s):
                add("Possibly mixed numeric values", "Medium", "Potential Issue", [column], invalid.sum(), "Mixed numbers and nonnumeric text labels; count is nonnumeric rows", "Some entries differ from the dominant numeric format.", "Review nonnumeric entries or use Clean mixed numeric before confirming a numeric conversion.", "These values may be valid categorical labels.", strings.iloc[np.flatnonzero(invalid)[:8]].tolist())
            if whitespace.any():
                add("Surrounding whitespace", "Low", "Confirmed Issue", [column], whitespace.sum(), "Compare stripped labels", "Whitespace can split equivalent labels.", "Preview trimming whitespace.", "Whitespace can occasionally be meaningful.", strings[whitespace].head(8).tolist())
            if masks['equivalent'].any():
                add("Equivalent category labels", "Low", "Potential Issue", [column], masks['equivalent'].sum(), "Rows in trimmed/lowercase labels with multiple original spellings", "Some labels differ only in case or whitespace.", "Review labels before standardizing.", "Case can carry domain meaning.")
            if unique > 20 and unique/n > .9:
                add("High cardinality / possible identifier", "Medium", "Potential Issue", [column], unique, "Distinct ratio > 90%", "Nearly every record has a different label.", "Check whether this is an identifier before modeling.", "Removing a meaningful feature can reduce predictive value.")
    numeric = frame.select_dtypes(include="number")
    if len(numeric.columns) <= 150:
        correlations = numeric.corr()
        for i, first in enumerate(correlations.columns):
            for second in correlations.columns[i+1:]:
                coefficient = correlations.loc[first, second]
                if abs(coefficient) > .95:
                    add("Strong numeric correlation", "Low", "Potential Issue", [first, second], n, "Absolute Pearson correlation > 0.95", "Features may be redundant. Association does not imply causation or prove leakage.", "Investigate feature provenance, especially if one column is the target.", "Deleting correlated features can remove useful information.", [float(coefficient)])
    return issues


def profile(frame: pd.DataFrame, _outlier_masks=None) -> dict:
    fields = []
    for c in frame:
        checkpoint()
        s = frame[c]
        present = int(s.notna().sum())
        item = {"name": c, "type": str(s.dtype), "missing": int(s.isna().sum()), "unique": int(s.nunique()), "missing_percent": float(s.isna().mean()*100) if len(s) else 0.,
                "present": present, "unique_percent": float(s.nunique()/max(1,present)*100),
                "bytes": int(s.memory_usage(index=False, deep=True)),
                "examples": [str(v)[:180] for v in s.dropna().drop_duplicates().head(4)],
                "kind": "Boolean" if pd.api.types.is_bool_dtype(s) else "Numeric" if pd.api.types.is_numeric_dtype(s) else "Date / time" if pd.api.types.is_datetime64_any_dtype(s) else "Text / category"}
        name_tokens = str(c).lower().replace("-", "_").split("_")
        if present > 1 and item["unique"] == present and any(token in {"id", "uuid", "identifier"} for token in name_tokens):
            item["role_hint"] = "Likely identifier"
        elif item["kind"] == "Date / time":
            item["role_hint"] = "Date / time"
        elif item["kind"] == "Text / category":
            sample = s.dropna().head(20).astype(str)
            looks_dated = len(sample) and sample.str.match(r"^\d{4}-\d\d-\d\d(?:$|[ T])").all()
            item["role_hint"] = ("Likely date / time" if looks_dated else
                                 "Category" if item["unique"] <= 50 else "Text")
        else:
            item["role_hint"] = "Numeric feature" if item["kind"] == "Numeric" else "Boolean feature"
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            finite=s.replace([float("inf"),float("-inf")],float("nan"))
            item.update(finite=int(finite.notna().sum()), infinite=int(s.isin([float('inf'),float('-inf')]).sum()), zero=int((finite==0).sum()), negative=int((finite<0).sum()))
            for name, value in {"mean": finite.mean(), "median": finite.median(), "std": finite.std(), "min": finite.min(), "max": finite.max(), "q1": finite.quantile(.25), "q3": finite.quantile(.75)}.items():
                import math
                item[name] = float(value) if pd.notna(value) and math.isfinite(float(value)) else None
            from .preprocessing import iqr_evidence,_json_value
            try:mask,bounds=iqr_evidence(frame,c)
            except ValueError as exc:
                mask=np.zeros(len(frame),dtype=bool);bounds={'outlier_count':None,'error':str(exc)}
            if _outlier_masks is not None and bounds.get('outlier_count') is not None:
                _outlier_masks[c]=mask
            item['outliers']=bounds
            positions=np.flatnonzero(mask);median=finite.median()
            distances=np.abs(finite.iloc[positions].to_numpy(dtype=float,na_value=np.nan)-float(median)) if len(positions) else np.array([])
            ranked=positions[np.argsort(-distances,kind='stable')[:3]]
            item['outlier_examples']=[{'row':int(i)+1,'value':_json_value(s.iloc[i])} for i in ranked]
        item["top_values"] = [{"value": str(k), "count": int(v), "percent": float(v/max(1,len(s))*100)} for k,v in s.value_counts().head(8).items()]
        fields.append(item)
    missing_rows=int(frame.isna().any(axis=1).sum())
    return {"rows": len(frame), "columns": len(frame.columns), "bytes": int(frame.memory_usage(deep=True).sum()), "fields": fields,
            "total_cells": int(frame.size), "rows_with_missing": missing_rows,
            "complete_rows": len(frame)-missing_rows, "empty_rows": int(frame.isna().all(axis=1).sum()),
            "duplicate_members": int(frame.duplicated(keep=False).sum()), "duplicate_rows":int(frame.duplicated().sum()),
            "constant_columns": sum(f['unique']==1 for f in fields), "empty_columns": sum(f['present']==0 for f in fields)}
