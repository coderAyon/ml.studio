"""Offline discovery, typed dataset exchange and fixed launch commands for optional tools."""
import csv
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd

from .arff_io import export_arff
from .jobs import checkpoint


@dataclass(frozen=True)
class Installation:
    engine: str
    root: Path
    executable: Path
    version: str


# Engine, display name, Java entry point (Orange uses its own Python), accepts data
TOOLS = {
    "explorer": ("weka", "Explorer", "weka.gui.explorer.Explorer", True),
    "experimenter": ("weka", "Experimenter", "weka.gui.experiment.Experimenter", False),
    "knowledgeflow": ("weka", "KnowledgeFlow", "weka.gui.knowledgeflow.KnowledgeFlow", False),
    "workbench": ("weka", "Workbench", "weka.gui.WorkbenchApp", True),
    "chooser": ("weka", "GUI Chooser", "weka.gui.GUIChooserApp", False),
    "canvas": ("orange", "Orange Canvas", None, True),
}


def default_roots(engine):
    for name in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if not os.environ.get(name):
            continue
        base = Path(os.environ[name])
        if name == "LOCALAPPDATA":
            base /= "Programs"
        yield from sorted(base.glob("Weka*" if engine == "weka" else "Orange*"), reverse=True)
    if engine == "orange":
        for name in ("CONDA_PREFIX", "VIRTUAL_ENV"):
            if os.environ.get(name):
                yield Path(os.environ[name])


def find_installation(engine, roots=None):
    if engine not in {"weka", "orange"}:
        raise ValueError("Choose Weka or Orange.")
    for root in default_roots(engine) if roots is None else roots:
        root = Path(root).resolve()
        if engine == "orange":
            for exe in (root/"python.exe", root/"Scripts/python.exe"):
                packages = root/"Lib/site-packages"
                if exe.is_file() and (packages/"Orange/canvas/__main__.py").is_file():
                    versions = sorted(packages.glob("orange3-*.dist-info"))
                    version = versions[-1].name[8:-10] if versions else ""
                    return Installation(engine, root, exe, version)
        elif (root/"weka.jar").is_file():
            try:
                with ZipFile(root/"weka.jar") as jar:
                    jar.getinfo("weka/gui/explorer/Explorer.class")
                    jar.getinfo("weka/gui/GUIChooserApp.class")
                    version = jar.read("weka/core/version.txt").decode("ascii").strip()
                    if re.fullmatch(r"\d+(?:-\d+)+", version):
                        version = version.replace("-", ".")
            except (OSError, KeyError, UnicodeError, BadZipFile):
                continue
            java = [root/"jre/bin/javaw.exe", *sorted((root/"jre").glob("*/bin/javaw.exe"))]
            if os.environ.get("JAVA_HOME"):
                java.append(Path(os.environ["JAVA_HOME"])/"bin/javaw.exe")
            system_java = shutil.which("javaw.exe")
            if system_java:
                java.append(Path(system_java))
            for exe in java:
                if exe.is_file():
                    return Installation(engine, root, exe, version)
    return None


def _column_type(series, target, task):
    if series.name == target:
        if task == "classification":
            return "discrete"
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError("Choose a numeric outcome for regression.")
        return "continuous"
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series):
        return "discrete"
    if pd.api.types.is_numeric_dtype(series):
        return "continuous"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "time"
    return "discrete" if series.nunique() <= 100 else "string"


def snapshot_dataset(frame, directory, name, engine, target=None, task="classification"):
    """Produce a new, stable path so projects saved by either workbench can reopen it."""
    if engine not in {"weka", "orange"} or task not in {"classification", "regression"}:
        raise ValueError("Invalid workbench or outcome type.")
    if frame.empty or not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame):
        raise ValueError("Data exchange needs rows and unique, nonempty column names.")
    if target is not None and target not in frame:
        raise ValueError("Select an outcome column from the current dataset.")
    kinds = {}
    for col in frame:
        checkpoint()
        series = frame[col]
        kinds[col] = _column_type(series, target, task)
        if pd.api.types.is_numeric_dtype(series) and np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Replace infinite values in {col!r} before sending this dataset.")
        if kinds[col] == "continuous" and pd.api.types.is_integer_dtype(series):
            large = series[series.gt(2**53) | series.lt(-2**53)]
            if any(int(float(v)) != int(v) for v in large.unique()):
                raise ValueError(f"Numeric storage in this workbench would lose precision in {col!r}. Use a text or categorical column to preserve identifiers.")
        if engine == "orange":
            # Orange strips names and reserves these literal strings as missing in tab files.
            if col != col.strip() or kinds[col] in {"discrete", "string"} and any(
                isinstance(value, str) and (value != value.strip() or value in {"?", "nan", ".", "", "NA", "~"})
                for value in series.dropna().unique()
            ):
                raise ValueError(f"Orange's tab reader would change a name or text value in {col!r}. Rename or recode it before sending.")
    folder = Path(directory)/uuid4().hex
    folder.mkdir(parents=True)
    path = folder/("dataset.arff" if engine == "weka" else "dataset.tab")
    try:
        if engine == "weka":
            columns = [c for c in frame if c != target] + ([target] if target is not None else [])
            copy = frame.loc[:, columns].copy(deep=False)
            for col in columns:
                if kinds[col] == "discrete":
                    copy[col] = copy[col].astype("category")
            export_arff(copy, path, relation=name)
        else:
            with path.open("x", encoding="utf-8", newline="") as out:
                writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                writer.writerow(frame.columns)
                writer.writerow(kinds.values())
                writer.writerow(["class" if c == target else "meta" if kinds[c] == "string" else "" for c in frame])
                for i, row in enumerate(frame.itertuples(index=False, name=None)):
                    if i % 512 == 0:
                        checkpoint()
                    cells = ["" if pd.isna(v) else v for v in row]
                    if all(v == "" for v in cells):
                        # Orange skips empty records before stripping whitespace. A
                        # quoted tab keeps an all-missing, text-only record as well.
                        index = next((j for j, kind in enumerate(kinds.values()) if kind != "string"), None)
                        if index is None:
                            cells[0] = "\t"
                        else:
                            cells[index] = "?"
                    writer.writerow(cells)
        checkpoint()
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        folder.rmdir()
        raise


def launch_spec(installation, tool, snapshot=None):
    if tool not in TOOLS or TOOLS[tool][0] != installation.engine:
        raise ValueError("Choose a tool from the installed workbench.")
    if snapshot is not None and not TOOLS[tool][3]:
        raise ValueError("Open this tool empty, then choose its inputs.")
    extension = ".arff" if installation.engine == "weka" else ".tab"
    if snapshot is not None and Path(snapshot).suffix.casefold() != extension:
        raise ValueError(f"This workbench expects a {extension} dataset.")
    env = os.environ.copy()
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        env["PATH"] = os.pathsep.join(entry for entry in os.get_exec_path(env)
                                      if entry and not Path(entry).resolve().is_relative_to(bundle))
    if installation.engine == "weka":
        argv = [str(installation.executable)]
        release = installation.executable.parent.parent/"release"
        if release.is_file():
            match = re.search(r'JAVA_VERSION="(\d+)', release.read_text(encoding="utf-8", errors="replace"))
            if match and int(match[1]) >= 9:
                argv.append("--add-opens=java.base/java.lang=ALL-UNNAMED")
        argv.extend(["-Dfile.encoding=UTF-8", "-cp", str(installation.root/"weka.jar"), TOOLS[tool][2]])
    else:
        for key in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH",
                    "QTWEBENGINEPROCESS_PATH", "QTWEBENGINE_RESOURCES_PATH", "QTWEBENGINE_LOCALES_PATH",
                    "QT_API", "QML2_IMPORT_PATH", "QT_QPA_PLATFORM"):
            env.pop(key, None)
        root = installation.root
        env["PATH"] = os.pathsep.join(map(str, [root, root/"Library/bin", root/"Scripts", env.get("PATH", "")]))
        if (root/"conda-meta").is_dir():
            env["CONDA_PREFIX"] = str(root)
        adapter = Path(__file__).parent/"assets/orange_canvas.py"
        argv = [str(installation.executable), "-I", str(adapter)]
    if snapshot is not None:
        argv.append(str(snapshot))
    return argv, env
