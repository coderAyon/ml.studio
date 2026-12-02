"""Reviewable dataset recipes executed by the shared transformation engine."""
import json
from dataclasses import asdict

import numpy as np

from .data import Transformation
from .jobs import checkpoint

# The descriptor is also the editor schema. Each option is validated again before execution.
OPERATIONS = {
    "Fill missing": ("Cleaning", "column", "method", ["auto", "mean", "median", "mode", "constant"]),
    "Drop missing rows": ("Cleaning", "optional", "", []),
    "Remove duplicates": ("Cleaning", "none", "", []),
    "Cap outliers (IQR)": ("Cleaning", "column", "", []),
    "Clean mixed numeric": ("Cleaning", "column", "mode", ["extract", "coerce"]),
    "Replace infinity with missing": ("Cleaning", "column", "", []),
    "Remove sparse feature": ("Cleaning", "column", "threshold", []),
    "Normalize feature": ("Scaling", "column", "method", ["standard", "minmax", "robust", "maxabs"]),
    "Transform measurement": ("Scaling", "column", "method", ["log", "sqrt", "rank", "yeo_johnson"]),
    "One-hot encode": ("Encoding", "column", "", []),
    "Encode category": ("Encoding", "column", "method", ["ordinal", "frequency"]),
    "Discretize feature": ("Binning", "column", "method", ["uniform", "quantile", "kmeans"]),
    "Calculate feature": ("Feature engineering", "column", "operator", ["+", "-", "*", "/"]),
    "Extract date part": ("Feature engineering", "column", "part", ["year", "month", "day", "weekday", "hour"]),
    "Trim whitespace": ("Text", "column", "", []),
    "Lowercase labels": ("Text", "column", "", []),
    "Standardize text case": ("Text", "column", "case", ["title", "lower", "upper"]),
    "Keep columns": ("Selection", "multiple", "", []),
    "Drop columns": ("Selection", "multiple", "", []),
    "Reorder columns": ("Selection", "multiple", "", []),
    "Filter numeric range": ("Rows", "column", "bounds", []),
    "Randomize rows": ("Rows", "none", "seed", []),
}


def validate_recipe(steps):
    if not isinstance(steps, list) or len(steps) > 32:
        raise ValueError("Use up to 32 preprocessing steps.")
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"operation", "columns", "value", "enabled"}:
            raise ValueError("This recipe contains an invalid step.")
        op = step["operation"]
        if not isinstance(op, str) or op not in OPERATIONS or type(step["enabled"]) is not bool:
            raise ValueError("Choose a preprocessing operation from the catalog.")
        _, selection, _, _ = OPERATIONS[op]
        cols, value = step["columns"], step["value"]
        if (not isinstance(cols, list) or len(cols) > 300
                or any(not isinstance(c, str) or not c.strip() for c in cols)
                or len(set(cols)) != len(cols) or not isinstance(value, dict) or len(json.dumps(value)) > 10000):
            raise ValueError("Check the columns and settings in your recipe.")
        if step["enabled"] and (selection == "column" and len(cols) != 1 or
                                selection == "multiple" and not cols or
                                selection == "optional" and len(cols) > 1 or
                                selection == "none" and cols):
            raise ValueError(f"Select the columns for {op}.")
    return steps


def review_recipe(frame, steps, target="", task="classification", selected=None):
    from .preprocessing import (
        EXPLORATORY_OPERATIONS,
        _preview,
        cleaning_receipt,
        normalization_parameters,
        target_shift,
    )
    validate_recipe(steps)
    if selected is not None and (type(selected) is not int or not 0 <= selected < len(steps)):
        raise ValueError("Select a step to preview.")
    current = before = frame
    details, plan = [], []
    shown = range(len(steps)) if selected is None else range(selected + 1)
    for i in shown:
        checkpoint()
        step = steps[i]
        operation, columns, settings = step["operation"], step["columns"], step["value"]
        if not step["enabled"]:
            details.append({"step": i, "status": "Disabled"})
            if i == selected:
                before = current
            continue
        if any(c not in current for c in columns):
            raise ValueError(f"Step {i + 1}: select columns available at this step.")
        if target and operation in {"Calculate feature", "Extract date part", "Filter numeric range"} and (
            target in columns or operation == "Calculate feature" and settings.get("other") == target
        ):
            raise ValueError(f"Step {i + 1}: choose input features instead of the designated outcome.")
        if target and (operation == "Drop columns" and target in columns or
                       operation == "Keep columns" and target not in columns or
                       operation in {"Fill missing", "Cap outliers (IQR)", "Clean mixed numeric", "Replace infinity with missing",
                                     "Remove sparse feature", "Normalize feature", "Transform measurement",
                                     "One-hot encode", "Encode category", "Discretize feature",
                                     "Trim whitespace", "Lowercase labels", "Standardize text case"} and target in columns):
            raise ValueError(f"Step {i + 1}: keep the designated outcome column unchanged.")
        previous = current
        try:
            if operation == "Normalize feature":
                settings = normalization_parameters(current, columns[0], settings.get("method", "standard"))
            change = Transformation(operation, columns, json.dumps(settings, allow_nan=False))
            current = change.preview(current)
            if current.empty or current.shape[1] > 500:
                raise ValueError("Keep at least one row and 1–500 columns.")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Step {i + 1} ({operation}): {exc}") from exc
        if i == selected:
            before = previous
        plan.append(asdict(change))
        details.append({"step": i, "status": "Ready", "before_rows": len(previous),
                        "after_rows": len(current), "before_columns": previous.shape[1],
                        "after_columns": current.shape[1], "output_fields": list(current.columns)})
    if not plan:
        raise ValueError("Enable at least one step before previewing.")
    combined = Transformation("Apply preprocessing pipeline", [], json.dumps({"batch_operations": plan}, allow_nan=False))
    learned = any(step["operation"] in EXPLORATORY_OPERATIONS for step in plan)
    summary = {
        "before_rows": len(before), "after_rows": len(current), "before_columns": before.shape[1],
        "after_columns": current.shape[1], "affected_rows": None, "changed_cells": None,
        "removed_rows": len(before)-len(current), "removed_columns": max(0, before.shape[1]-current.shape[1]),
        "before_missing": int(before.isna().sum().sum()), "after_missing": int(current.isna().sum().sum()),
        "before_duplicates": int(before.duplicated().sum()), "after_duplicates": int(current.duplicated().sum()),
    }
    receipt = cleaning_receipt(before, current, summary, "", combined.operation)
    receipt["requires_training_fold_fit"] = learned
    receipt["target_shift"] = target_shift(before, current, target, task)
    return {
        "steps": details, "receipt": receipt, "operation": asdict(combined), "operations": [asdict(combined)],
        "before": _preview(before, np.arange(min(len(before), 30)), []),
        "after": _preview(current, np.arange(min(len(current), 30)), []),
        "summary": summary, "column": "", "bounds": [], "type_changes": [],
        "aligned_rows": False, "after_scope": "Before and after show the first 30 rows in each version.",
        "exploratory": learned, "caution": "", "note": "",
    }
