"""Worker-process entry point for Code Lab's persistent local Python kernel."""
from __future__ import annotations

from .code_commands import CodeCommandError, CodeCommands

import ast
import base64
import builtins
import contextlib
import difflib
import importlib.util
import io
import json
import math
import re
import shlex
import socket
import subprocess
import sys
import tokenize
import traceback

MAX_OUTPUT_TEXT = 24_000
MAX_FRAME_BYTES = 300_000
MAX_TABLE_ROWS = 40
MAX_TABLE_COLUMNS = 14
MAX_DISPLAY_VALUES = 3
PYTHON_IMPORTS = {
    "train_test_split": "sklearn.model_selection",
    "cross_val_score": "sklearn.model_selection",
    "cross_validate": "sklearn.model_selection",
    "GridSearchCV": "sklearn.model_selection",
    "RandomizedSearchCV": "sklearn.model_selection",
    "KFold": "sklearn.model_selection",
    "StratifiedKFold": "sklearn.model_selection",
    "Pipeline": "sklearn.pipeline",
    "ColumnTransformer": "sklearn.compose",
    "SimpleImputer": "sklearn.impute",
    "StandardScaler": "sklearn.preprocessing",
    "MinMaxScaler": "sklearn.preprocessing",
    "OneHotEncoder": "sklearn.preprocessing",
    "LabelEncoder": "sklearn.preprocessing",
    "LinearRegression": "sklearn.linear_model",
    "LogisticRegression": "sklearn.linear_model",
    "Ridge": "sklearn.linear_model",
    "RandomForestClassifier": "sklearn.ensemble",
    "RandomForestRegressor": "sklearn.ensemble",
    "ExtraTreesClassifier": "sklearn.ensemble",
    "GradientBoostingClassifier": "sklearn.ensemble",
    "GradientBoostingRegressor": "sklearn.ensemble",
    "HistGradientBoostingClassifier": "sklearn.ensemble",
    "HistGradientBoostingRegressor": "sklearn.ensemble",
    "AdaBoostClassifier": "sklearn.ensemble",
    "GaussianNB": "sklearn.naive_bayes",
    "MultinomialNB": "sklearn.naive_bayes",
    "DecisionTreeClassifier": "sklearn.tree",
    "DecisionTreeRegressor": "sklearn.tree",
    "KNeighborsClassifier": "sklearn.neighbors",
    "KNeighborsRegressor": "sklearn.neighbors",
    "SVC": "sklearn.svm",
    "SVR": "sklearn.svm",
    "KMeans": "sklearn.cluster",
    "DBSCAN": "sklearn.cluster",
    "AgglomerativeClustering": "sklearn.cluster",
    "PCA": "sklearn.decomposition",
    "accuracy_score": "sklearn.metrics",
    "precision_score": "sklearn.metrics",
    "recall_score": "sklearn.metrics",
    "f1_score": "sklearn.metrics",
    "roc_auc_score": "sklearn.metrics",
    "silhouette_score": "sklearn.metrics",
    "classification_report": "sklearn.metrics",
    "confusion_matrix": "sklearn.metrics",
    "mean_squared_error": "sklearn.metrics",
    "r2_score": "sklearn.metrics",
}
PYTHON_ALIASES = {
    "sns": "import seaborn as sns",
    "sm": "import statsmodels.api as sm",
    "px": "import plotly.express as px",
}
PYTHON_DISTRIBUTIONS = {
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "imblearn": "imbalanced-learn",
    "bs4": "beautifulsoup4",
    "yaml": "PyYAML",
    **{name: name for name in (
        "seaborn", "statsmodels", "plotly", "xgboost", "lightgbm", "catboost",
        "shap", "openpyxl", "polars", "duckdb", "torch", "tensorflow",
    )},
}
PACKAGE_IMPORT_EXAMPLES = {
    "matplotlib": ("matplotlib", "import matplotlib.pyplot as plt"),
    "numpy": ("numpy", "import numpy as np"),
    "pandas": ("pandas", "import pandas as pd"),
    "scipy": ("scipy", "import scipy"),
    "scikit-learn": ("sklearn", "import sklearn"),
    "seaborn": ("seaborn", "import seaborn as sns"),
    "statsmodels": ("statsmodels", "import statsmodels.api as sm"),
    "plotly": ("plotly", "import plotly.express as px"),
    "pillow": ("PIL", "from PIL import Image"),
    "opencv-python": ("cv2", "import cv2"),
    "imbalanced-learn": ("imblearn", "import imblearn"),
    "beautifulsoup4": ("bs4", "from bs4 import BeautifulSoup"),
    "pyyaml": ("yaml", "import yaml"),
    "xgboost": ("xgboost", "import xgboost"),
    "lightgbm": ("lightgbm", "import lightgbm"),
    "catboost": ("catboost", "import catboost"),
    "shap": ("shap", "import shap"),
    "openpyxl": ("openpyxl", "import openpyxl"),
    "polars": ("polars", "import polars as pl"),
    "duckdb": ("duckdb", "import duckdb"),
    "torch": ("torch", "import torch"),
    "tensorflow": ("tensorflow", "import tensorflow as tf"),
}


def _closest_name(name, candidates, cutoff=0.72):
    if not isinstance(name, str) or len(name) < 2:
        return None
    ranked = sorted(
        ((difflib.SequenceMatcher(a=name, b=candidate).ratio(), candidate)
         for candidate in set(candidates) if isinstance(candidate, str) and candidate != name),
        reverse=True,
    )
    if not ranked or ranked[0][0] < cutoff:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
        return None
    return ranked[0][1]


def _replace_name(source, name, replacement, attribute=False):
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return None
    significant = [token for token in tokens if token.type not in {
        tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
    }]
    matches = []
    for index, token in enumerate(significant):
        if token.type != tokenize.NAME or token.string != name:
            continue
        if attribute and (index == 0 or significant[index - 1].type != tokenize.OP or significant[index - 1].string != "."):
            continue
        matches.append(token)
    if not matches:
        return None
    lines = source.splitlines(keepends=True)
    for token in reversed(matches):
        line = token.start[0] - 1
        start, end = token.start[1], token.end[1]
        lines[line] = lines[line][:start] + replacement + lines[line][end:]
    return "".join(lines)


def _fix_missing_colon(source, error):
    if error.msg != "expected ':'" or not error.lineno:
        return None
    lines = source.splitlines(keepends=True)
    index = error.lineno - 1
    if index >= len(lines):
        return None
    original = lines[index]
    ending = "\n" if original.endswith("\n") else ""
    line = original[:-1] if ending else original
    match = re.match(
        r"^(?P<statement>\s*(?:async\s+(?:def|for|with)|if|elif|for|while|def|class|with|except|else|try|finally)\b.*?)(?P<comment>\s+#.*)?$",
        line,
    )
    if not match or match.group("statement").rstrip().endswith(":"):
        return None
    lines[index] = match.group("statement").rstrip() + ":" + (match.group("comment") or "") + ending
    return "".join(lines)


def _pip_install_suggestion(source, error):
    """Explain pip shell commands typed into a regular Python cell."""
    if not isinstance(error, SyntaxError):
        return None
    command = re.fullmatch(r"(?:[!%]\s*)?pip(?:3)?\s+install\s+(.+)", source.strip(), flags=re.IGNORECASE | re.DOTALL)
    if not command:
        return None
    try:
        arguments = shlex.split(command.group(1))
    except ValueError:
        arguments = []
    requirements, skip_next = [], False
    value_options = {"-i", "-f", "--index-url", "--extra-index-url", "--trusted-host", "--find-links", "--constraint", "-c"}
    flag_options = {"-U", "--upgrade", "--pre", "--user", "--no-cache-dir", "--no-deps"}
    for argument in arguments:
        if skip_next:
            skip_next = False
            continue
        if argument in value_options:
            skip_next = True
            continue
        if argument in flag_options or (argument.startswith("--") and "=" in argument):
            continue
        if argument.startswith("-") or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9_,.-]+\])?(?:[<>=!~]{1,2}[A-Za-z0-9.*+_-]+)?",
            argument,
        ):
            return {"suggestion": "Use a dedicated cell containing `!pip install package` or `%pip install package`, or install it from the Add a Python package panel. Keep one plain package name in the cell; restart the kernel if it was already running."}
        requirements.append(argument)
    if skip_next or not requirements:
        return {"suggestion": "Use a dedicated cell containing `!pip install package` or `%pip install package`, or install it from the Add a Python package panel. Keep one plain package name in the cell; restart the kernel if it was already running."}

    package_names = [re.split(r"[\[<>=!~]", requirement, maxsplit=1)[0] for requirement in requirements]
    normalized = [re.sub(r"[-_.]+", "-", name).lower() for name in package_names]
    imports = []
    all_installed = True
    for name, package in zip(package_names, normalized):
        example = PACKAGE_IMPORT_EXAMPLES.get(package)
        module = example[0] if example else name.replace("-", "_")
        try:
            installed = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, AttributeError):
            installed = False
        all_installed &= installed
        if installed:
            imports.append(example[1] if example else f"import {module}")

    if all_installed:
        imports = list(dict.fromkeys(imports))
        extra = " Matplotlib's `plt` alias is already preloaded." if "matplotlib" in normalized else ""
        return {
            "suggestion": f"This is a terminal command, not Python code. {', '.join(f'`{name}`' for name in package_names)} is already installed in this Code Lab environment.{extra} Replace the install command with a Python import.",
            "corrected_source": "\n".join(imports),
        }

    if getattr(sys, "frozen", False):
        next_step = "This packaged app cannot add Python packages at runtime. The package must be added to the pinned dependencies and portable build, then the app must be rebuilt."
    else:
        install_command = subprocess.list2cmdline([sys.executable, "-m", "pip", "install", *requirements])
        next_step = f"Use a dedicated Code Lab cell with `!pip install {package_names[0]}` or install it from the Add a Python package panel. Then restart the Code Lab kernel. For a PowerShell command, use: {install_command}."
    result = {
        "suggestion": f"`pip install` is a terminal command, not Python code. To add {', '.join(f'`{name}`' for name in package_names)}, {next_step}"
    }
    if not getattr(sys, "frozen", False) and len(package_names) == 1 and re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", package_names[0]
    ):
        result["install_package"] = package_names[0]
    return result


def _python_fix_suggestion(source, error, namespace):
    if isinstance(error, CodeCommandError):
        result = {"suggestion": str(error)}
        if error.corrected_source is not None:
            result["corrected_source"] = error.corrected_source
        return result
    if isinstance(error, ModuleNotFoundError):
        missing = getattr(error, "name", None)
        root = missing.split(".", 1)[0] if isinstance(missing, str) else None
        if root:
            try:
                root_is_installed = importlib.util.find_spec(root) is not None
            except (ImportError, ValueError, AttributeError):
                root_is_installed = False
            if not root_is_installed:
                package = PYTHON_DISTRIBUTIONS.get(root)
                typo = _closest_name(root, PYTHON_DISTRIBUTIONS)
                if package:
                    if getattr(sys, "frozen", False):
                        next_step = "This packaged build does not include it; it must be added to the pinned dependencies and release build."
                    else:
                        command = f"{subprocess.list2cmdline([sys.executable, '-m', 'pip', 'install', package])}"
                        next_step = f"Install it in this Python environment with: {command} — then restart the kernel."
                    result = {"suggestion": f"Python cannot find `{missing}`. The import uses the `{package}` package. {next_step}"}
                    if not getattr(sys, "frozen", False):
                        result["install_package"] = package
                    return result
                if typo:
                    corrected = _replace_name(source, root, typo)
                    result = {"suggestion": f"Python cannot find `{missing}`. Did you mean the `{typo}` module? Review the import before applying it."}
                    if corrected:
                        result["corrected_source"] = corrected
                    return result
            return {"suggestion": f"Python found `{root}` but could not load `{missing}`. Check the submodule spelling and whether the installed package version provides it."}
        return {"suggestion": "Python could not load this import. Check the module name and install its package in the same Python environment, then restart the kernel."}
    if isinstance(error, ImportError):
        name, owner = getattr(error, "name", None), getattr(error, "obj", None)
        if owner is None:
            missing_export = re.search(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"]", str(error))
            if missing_export:
                name = missing_export.group(1)
                owner = sys.modules.get(missing_export.group(2))
        replacement = _closest_name(name, dir(owner)) if name and owner is not None else None
        corrected = _replace_name(source, name, replacement) if replacement else None
        if corrected:
            return {"suggestion": f"`{name}` is not exported by this module. Did you mean `{replacement}`? Review the corrected import.",
                    "corrected_source": corrected}
        return {"suggestion": "This module loaded, but it does not export the requested name. Check the symbol spelling and the package's installed version."}
    if isinstance(error, AttributeError):
        name, owner = getattr(error, "name", None), getattr(error, "obj", None)
        replacement = _closest_name(name, dir(owner)) if name and owner is not None else None
        corrected = _replace_name(source, name, replacement, attribute=True) if replacement else None
        if corrected:
            return {"suggestion": f"Did you mean `{replacement}` on this object? Review the corrected code before applying it.",
                    "corrected_source": corrected}
        return {"suggestion": f"Check the spelling of `{name}` or whether this object supports it." if name else "Check the object and attribute used on this line."}
    if isinstance(error, NameError):
        name = getattr(error, "name", None)
        if name in PYTHON_ALIASES and name not in namespace:
            corrected = f"{PYTHON_ALIASES[name]}\n\n{source}"
            return {"suggestion": f"`{name}` is a common Python library alias. Add its import, then review the code before running it.",
                    "corrected_source": corrected}
        if name in PYTHON_IMPORTS and name not in namespace:
            corrected = f"from {PYTHON_IMPORTS[name]} import {name}\n\n{source}"
            return {"suggestion": f"`{name}` is available in scikit-learn. Add the import, then review the code before running it.",
                    "corrected_source": corrected}
        candidates = set(namespace) | set(vars(builtins)) | set(PYTHON_IMPORTS) | set(PYTHON_ALIASES)
        replacement = _closest_name(name, candidates)
        corrected = _replace_name(source, name, replacement) if replacement else None
        if corrected:
            if replacement in PYTHON_IMPORTS and replacement not in namespace:
                corrected = f"from {PYTHON_IMPORTS[replacement]} import {replacement}\n\n{corrected}"
            elif replacement in PYTHON_ALIASES and replacement not in namespace:
                corrected = f"{PYTHON_ALIASES[replacement]}\n\n{corrected}"
            return {"suggestion": f"Did you mean `{replacement}`? Review the corrected code before applying it.",
                    "corrected_source": corrected}
        return {"suggestion": f"`{name}` is not defined. Check its spelling or import it before using it." if name else "Check that every name is defined or imported before use."}
    if isinstance(error, SyntaxError):
        package_hint = _pip_install_suggestion(source, error)
        if package_hint:
            return package_hint
        corrected = _fix_missing_colon(source, error)
        if corrected:
            return {"suggestion": f"Python expected a colon after the statement on line {error.lineno}. Review the corrected code before applying it.",
                    "corrected_source": corrected}
        return {"suggestion": f"Check line {error.lineno or '?'}: {error.msg}. Review the brackets, indentation and statement punctuation."}
    return {}


class CapturedStream(io.StringIO):
    def __init__(self, outputs, name):
        super().__init__()
        self.outputs, self.name = outputs, name

    def write(self, text):
        if not isinstance(text, str) or not text:
            return 0
        remaining = MAX_OUTPUT_TEXT - sum(len(item.get("text", "")) for item in self.outputs if item.get("kind") == "stream")
        if remaining <= 0:
            return len(text)
        chunk = text[:remaining]
        if self.outputs and self.outputs[-1].get("kind") == "stream" and self.outputs[-1].get("name") == self.name:
            self.outputs[-1]["text"] += chunk
        else:
            self.outputs.append({"kind": "stream", "name": self.name, "text": chunk})
        return len(text)


def _scalar(value):
    import numpy as np
    import pandas as pd

    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:120]
    if isinstance(value, bytes):
        return repr(value[:500])
    return repr(value)[:2_000]


def _figure_output(figure):
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format="png", dpi=90, bbox_inches="tight")
        data = buffer.getvalue()
        if len(data) > MAX_FRAME_BYTES:
            return {"kind": "text", "text": "Plot omitted: image exceeds the 480 KB notebook output limit."}
        return {"kind": "image", "mime": "image/png", "data": base64.b64encode(data).decode("ascii"), "alt": "Python plot"}
    except Exception as exc:
        return {"kind": "text", "text": f"Plot could not be rendered: {type(exc).__name__}: {exc}"[:1_000]}
    finally:
        buffer.close()


def _value_output(value):
    import numpy as np
    import pandas as pd

    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        shown = value.iloc[:MAX_TABLE_ROWS, :MAX_TABLE_COLUMNS]
        rows = [[_scalar(item) for item in row] for row in shown.itertuples(index=False, name=None)]
        columns = [str(name)[:300] for name in shown.columns]
        text = shown.to_string(max_rows=MAX_TABLE_ROWS, max_cols=MAX_TABLE_COLUMNS, show_dimensions=True)
        return {"kind": "table", "columns": columns, "rows": rows,
                "rows_total": len(value), "columns_total": len(value.columns),
                "truncated": len(value) > len(shown) or len(value.columns) > len(shown.columns),
                "text": text[:MAX_OUTPUT_TEXT]}
    if isinstance(value, pd.Series):
        shown = value.iloc[:MAX_TABLE_ROWS]
        rows = [[_scalar(index), _scalar(item)] for index, item in shown.items()]
        text = value.head(MAX_TABLE_ROWS).to_string()
        return {"kind": "table", "columns": ["index", str(value.name or "value")[:300]],
                "rows": rows, "rows_total": len(value), "columns_total": 2,
                "truncated": len(value) > len(shown), "text": text[:MAX_OUTPUT_TEXT]}
    if isinstance(value, np.ndarray) and value.ndim in {1, 2}:
        frame = pd.DataFrame(value[:MAX_TABLE_ROWS] if value.ndim == 1 else value[:MAX_TABLE_ROWS, :MAX_TABLE_COLUMNS])
        return _value_output(frame)
    if hasattr(value, "savefig") and callable(value.savefig):
        return _figure_output(value)
    try:
        text = repr(value)
    except Exception as exc:
        text = f"<{type(value).__name__} repr failed: {type(exc).__name__}>"
    if len(text) > MAX_OUTPUT_TEXT:
        text = text[:MAX_OUTPUT_TEXT] + "… (output truncated)"
    return {"kind": "text", "text": text}


def _execute(source, namespace, pyplot):
    outputs = []
    stdout, stderr = CapturedStream(outputs, "stdout"), CapturedStream(outputs, "stderr")
    displayed = []
    namespace["display"] = lambda *values: displayed.extend(values)
    error = None
    commands = namespace.get("ml")
    if isinstance(commands, CodeCommands):
        commands.set_active_source(source)
    try:
        parsed = ast.parse(source, filename="<code cell>", mode="exec")
        final_expression = parsed.body[-1] if parsed.body and isinstance(parsed.body[-1], ast.Expr) else None
        if final_expression is not None:
            parsed.body = parsed.body[:-1]
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            if parsed.body:
                exec(compile(ast.fix_missing_locations(parsed), "<code cell>", "exec"), namespace, namespace)
            if final_expression is not None:
                expression = ast.Expression(final_expression.value)
                ast.copy_location(expression, final_expression)
                result = eval(compile(ast.fix_missing_locations(expression), "<code cell>", "eval"), namespace, namespace)
                if result is not None:
                    displayed.append(result)
    except BaseException as exc:
        error = {"kind": "error", "name": type(exc).__name__,
                 "text": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-MAX_OUTPUT_TEXT:]}
        error.update(_python_fix_suggestion(source, exc, namespace))
    if isinstance(commands, CodeCommands):
        commands.set_active_source(None)
    for value in displayed[:MAX_DISPLAY_VALUES]:
        output = _value_output(value)
        if output is not None:
            outputs.append(output)
    try:
        for index, number in enumerate(list(pyplot.get_fignums())[:2]):
            outputs.append(_figure_output(pyplot.figure(number)))
        pyplot.close("all")
    except Exception:
        pass
    if error is not None:
        outputs.append(error)
    if not outputs:
        outputs.append({"kind": "text", "text": "Cell ran with no output."})
    return {"ok": error is None, "outputs": outputs}


def run(host, port, token):
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    connection = socket.create_connection((host, port), timeout=5)
    reader = connection.makefile("rb")
    writer = connection.makefile("wb")

    def send(value):
        writer.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")
        writer.flush()

    send({"type": "ready", "token": token})
    namespace = {"__name__": "__main__", "pd": pd, "np": np, "plt": plt,
                 "ml": CodeCommands()}
    while True:
        line = reader.readline()
        if not line:
            break
        try:
            request = json.loads(line)
            if request.get("op") != "execute" or not isinstance(request.get("source"), str):
                raise ValueError("Unsupported notebook request.")
            result = _execute(request["source"], namespace, plt)
            send({"id": request.get("id"), **result})
        except BaseException as exc:
            try:
                send({"id": request.get("id") if isinstance(request, dict) else None,
                      "ok": False, "outputs": [{"kind": "error", "name": type(exc).__name__,
                                                   "text": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-MAX_OUTPUT_TEXT:]}]})
            except Exception:
                break
    try:
        reader.close()
        writer.close()
    finally:
        connection.close()
    return 0


def main(arguments=None):
    args = list(sys.argv[1:] if arguments is None else arguments)
    if len(args) != 3 or args[0] != "127.0.0.1":
        return 2
    try:
        port = int(args[1])
        if not 1 <= port <= 65535 or len(args[2]) < 32:
            return 2
        return run(args[0], port, args[2])
    except Exception:
        return 1
