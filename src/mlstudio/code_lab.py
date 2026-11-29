"""Notebook document helpers and the isolated local Python kernel controller."""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from .jobs import checkpoint

MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024
MAX_NOTEBOOK_CELLS = 100
MAX_CELL_CHARS = 100_000
MAX_TOTAL_SOURCE_CHARS = 1_000_000
MAX_NOTEBOOK_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_CELL_OUTPUT_BYTES = 1_500_000
MAX_PROTOCOL_BYTES = 4 * 1024 * 1024
PACKAGE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z")
PACKAGE_CELL_PATTERN = re.compile(
    r"\s*(?:[!%]\s*)?(?:(?:python|python3)\s+-m\s+)?pip(?:3)?\s+install(?:\s+(.*?))?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
PACKAGE_INSTALL_TIMEOUT_SECONDS = 15 * 60


def validate_package_name(package_name):
    """Accept one plain PyPI distribution name, never pip flags or URLs."""
    if not isinstance(package_name, str):
        raise ValueError("Enter one Python package name, such as xgboost.")
    package_name = package_name.strip()
    if not PACKAGE_NAME_PATTERN.fullmatch(package_name):
        raise ValueError("Use one package name only (letters, numbers, dots, underscores or hyphens). Version pins and URLs are not supported here.")
    return package_name


def package_install_from_cell(source):
    """Return one validated package name for a supported notebook install cell."""
    if not isinstance(source, str):
        return None
    match = PACKAGE_CELL_PATTERN.fullmatch(source)
    if not match:
        return None
    try:
        arguments = shlex.split(match.group(1) or "")
    except ValueError as exc:
        raise ValueError("Could not read the package name. Use a cell such as `!pip install seaborn`.") from exc
    if len(arguments) != 1:
        raise ValueError("Install one plain package name per cell, for example `!pip install seaborn`. Version pins, URLs and pip flags are not supported.")
    return validate_package_name(arguments[0])


def install_python_package(package_name, timeout=PACKAGE_INSTALL_TIMEOUT_SECONDS):
    """Install a user-requested package into this app's Python environment."""
    package_name = validate_package_name(package_name)
    if getattr(sys, "frozen", False):
        raise ValueError("The packaged application cannot install Python packages. Add the dependency to the pinned build and rebuild the app.")

    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", package_name]
    options = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        process = subprocess.Popen(command, **options)
    except OSError as exc:
        return {"ok": False, "package": package_name,
                "output": f"Could not start pip with this Python interpreter: {exc}"}
    output_parts = []
    output_size = 0

    def capture_output():
        nonlocal output_size
        try:
            for chunk in iter(lambda: process.stdout.read(4096), ""):
                output_parts.append(chunk)
                output_size += len(chunk)
                while output_size > 48_000 and output_parts:
                    removed = output_parts.pop(0)
                    output_size -= len(removed)
        except (OSError, ValueError):
            return

    reader = threading.Thread(target=capture_output, name="mlstudio-package-output", daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            checkpoint()
            if time.monotonic() >= deadline:
                process.kill()
                process.wait(timeout=5)
                reader.join(timeout=2)
                return {
                    "ok": False,
                    "package": package_name,
                    "output": "Package installation timed out after 15 minutes. Check the network connection or package compatibility, then try again.",
                }
            time.sleep(0.1)
        reader.join(timeout=2)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        reader.join(timeout=2)
        raise

    output = "".join(output_parts).strip()
    if process.returncode == 0:
        return {"ok": True, "package": package_name, "output": output[-12_000:]}
    return {"ok": False, "package": package_name, "output": output[-12_000:] or f"pip exited with status {process.returncode}."}


def output_bytes(outputs):
    try:
        return len(json.dumps(outputs, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="replace"))
    except (TypeError, ValueError):
        return MAX_NOTEBOOK_OUTPUT_BYTES + 1


def bounded_outputs(outputs, limit):
    if output_bytes(outputs) <= limit:
        return outputs
    return [{"kind": "text", "text": "Output omitted to keep this notebook within its 8 MB output budget. Clear outputs or show a smaller result."}]


def new_cell(cell_type="code", source=""):
    if cell_type not in {"code", "markdown"}:
        raise ValueError("Code Lab supports Python code and Markdown note cells.")
    if not isinstance(source, str) or len(source) > MAX_CELL_CHARS:
        raise ValueError("A notebook cell must contain at most 100,000 characters.")
    return {"id": "cell-" + uuid4().hex[:16], "type": cell_type, "source": source,
            "outputs": [], "execution_count": None}


def valid_cell_id(value):
    return (isinstance(value, str) and 1 <= len(value) <= 64
            and all(char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in value))


def validate_cells(cells):
    """Validate editable notebook content; never trust output HTML from a notebook."""
    if not isinstance(cells, list) or not 1 <= len(cells) <= MAX_NOTEBOOK_CELLS:
        raise ValueError(f"A notebook must contain 1–{MAX_NOTEBOOK_CELLS} cells.")
    result, ids, total = [], set(), 0
    for item in cells:
        if not isinstance(item, dict):
            raise ValueError("Each notebook cell must be an object.")
        cell_type, source, cell_id = item.get("type"), item.get("source"), item.get("id")
        if cell_type not in {"code", "markdown"}:
            raise ValueError("Only Python code and Markdown note cells are supported.")
        if not isinstance(source, str) or len(source) > MAX_CELL_CHARS:
            raise ValueError("Each cell must contain at most 100,000 characters.")
        if not valid_cell_id(cell_id):
            raise ValueError("A notebook cell has an invalid identifier.")
        if cell_id in ids:
            raise ValueError("Notebook cell identifiers must be unique.")
        ids.add(cell_id)
        total += len(source)
        if total > MAX_TOTAL_SOURCE_CHARS:
            raise ValueError("Notebook source is larger than the 1 MB editing limit.")
        outputs = item.get("outputs", [])
        if not isinstance(outputs, list) or len(outputs) > 30:
            outputs = []
        # Only the structured outputs generated by this application are retained.
        safe_outputs = []
        for output in outputs:
            if not isinstance(output, dict):
                continue
            kind = output.get("kind")
            if kind in {"text", "stream", "error"} and isinstance(output.get("text"), str):
                safe_outputs.append({k: output[k] for k in ("kind", "name", "text") if k in output and isinstance(output[k], str)})
            elif kind == "table" and isinstance(output.get("columns"), list) and isinstance(output.get("rows"), list):
                safe_outputs.append({k: output[k] for k in ("kind", "columns", "rows", "rows_total", "columns_total", "text") if k in output})
            elif kind == "image" and output.get("mime") == "image/png" and isinstance(output.get("data"), str) and len(output["data"]) <= 600_000:
                safe_outputs.append({"kind": "image", "mime": "image/png", "data": output["data"], "alt": str(output.get("alt", "Python plot"))[:120]})
        count = item.get("execution_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            count = None
        result.append({"id": cell_id, "type": cell_type, "source": source,
                       "outputs": safe_outputs if cell_type == "code" else [],
                       "execution_count": count if cell_type == "code" else None})
    return result


def decode_ipynb(raw):
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_NOTEBOOK_BYTES:
        raise ValueError("Notebook file must be smaller than 8 MB.")
    try:
        document = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("This is not a valid UTF-8 Jupyter notebook.") from exc
    if not isinstance(document, dict) or document.get("nbformat") != 4 or not isinstance(document.get("cells"), list):
        raise ValueError("Only Jupyter notebook format version 4 is supported.")
    if len(document["cells"]) > MAX_NOTEBOOK_CELLS:
        raise ValueError(f"A notebook can contain at most {MAX_NOTEBOOK_CELLS} cells.")
    if not document["cells"]:
        return [new_cell()]
    cells, seen_ids = [], set()
    for item in document["cells"]:
        if not isinstance(item, dict) or item.get("cell_type") not in {"code", "markdown"}:
            raise ValueError("Only Python code and Markdown note cells can be imported.")
        source = item.get("source", "")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            raise ValueError("A notebook cell contains invalid source text.")
        cell = new_cell(item["cell_type"], source)
        cell_id = item.get("id")
        if valid_cell_id(cell_id) and cell_id not in seen_ids:
            cell["id"] = cell_id
        while cell["id"] in seen_ids:
            cell["id"] = new_cell()["id"]
        seen_ids.add(cell["id"])
        cells.append(cell)
    return validate_cells(cells)


def encode_ipynb(cells):
    safe = validate_cells(cells)
    notebook_cells = []
    for cell in safe:
        if cell["type"] == "markdown":
            notebook_cells.append({"cell_type": "markdown", "id": cell["id"], "metadata": {},
                                   "source": cell["source"].splitlines(keepends=True)})
            continue
        outputs = []
        for output in cell["outputs"]:
            kind = output.get("kind")
            if kind == "stream":
                outputs.append({"output_type": "stream", "name": output.get("name", "stdout"), "text": output["text"].splitlines(keepends=True)})
            elif kind == "error":
                text = output["text"]
                outputs.append({"output_type": "error", "ename": output.get("name", "PythonError"),
                                "evalue": text.splitlines()[-1] if text.splitlines() else "Python cell failed",
                                "traceback": text.splitlines()})
            elif kind in {"text", "table"}:
                text = output.get("text", "")
                outputs.append({"output_type": "execute_result", "execution_count": cell["execution_count"],
                                "metadata": {}, "data": {"text/plain": text.splitlines(keepends=True)}})
            elif kind == "image":
                outputs.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": output["data"], "text/plain": [output.get("alt", "Python plot")]}})
        notebook_cells.append({"cell_type": "code", "id": cell["id"], "execution_count": cell["execution_count"],
                               "metadata": {}, "outputs": outputs,
                               "source": cell["source"].splitlines(keepends=True)})
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3 (ML Studio)", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write_ipynb(path, cells):
    destination = Path(path)
    payload = json.dumps(encode_ipynb(cells), ensure_ascii=False, indent=1).encode("utf-8", errors="replace")
    if len(payload) > MAX_NOTEBOOK_BYTES:
        raise ValueError("Notebook export is larger than 8 MB. Clear large outputs and try again.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=destination.parent, prefix=destination.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class NotebookKernel:
    """One persistent Python process, connected to the app over an authenticated loopback socket."""

    def __init__(self, working_directory=None):
        self._lock = threading.RLock()
        self._server = None
        self._connection = None
        self._process = None
        self._buffer = bytearray()
        self._execution_count = 0
        self._request_id = 0
        self._working_directory = Path(working_directory or Path.cwd()).resolve()
        self._working_directory.mkdir(parents=True, exist_ok=True)

    @property
    def working_directory(self):
        return self._working_directory

    def set_working_directory(self, path):
        """Change the notebook's relative-file root and restart its process."""
        destination = Path(path).resolve()
        if not destination.is_dir():
            raise ValueError("The Code Lab project folder does not exist.")
        with self._lock:
            if destination != self._working_directory:
                self._dispose()
                self._working_directory = destination
                self._execution_count = 0

    @property
    def running(self):
        return self._process is not None and self._process.poll() is None

    def _command(self, host, port, token):
        args = ["--notebook-kernel", host, str(port), token]
        if getattr(sys, "frozen", False):
            return [sys.executable, *args]
        entry = Path(__file__).resolve().parents[2] / "main.py"
        if not entry.is_file():
            raise RuntimeError("The local Python kernel launcher was not found.")
        return [sys.executable, str(entry), *args]

    def _readline(self):
        while True:
            at = self._buffer.find(b"\n")
            if at >= 0:
                raw = bytes(self._buffer[:at])
                del self._buffer[:at + 1]
                return raw
            if len(self._buffer) > MAX_PROTOCOL_BYTES:
                raise RuntimeError("Python kernel response exceeded the 4 MB protocol limit.")
            checkpoint()
            if self._process is None or self._process.poll() is not None:
                raise RuntimeError("Python kernel stopped unexpectedly. Restart it and try again.")
            try:
                part = self._connection.recv(65536)
            except socket.timeout:
                continue
            if not part:
                raise RuntimeError("Python kernel disconnected. Restart it and try again.")
            self._buffer.extend(part)

    def _start(self):
        if self.running and self._connection is not None:
            return
        self._dispose()
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(0.1)
        self._server = server
        host, port = server.getsockname()
        token = secrets.token_urlsafe(32)
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                   "cwd": str(self._working_directory)}
        if os.name == "nt":
            options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = subprocess.Popen(self._command(host, port, token), **options)
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                checkpoint()
                if self._process.poll() is not None:
                    raise RuntimeError("Python kernel exited during startup. Check the local Python environment.")
                try:
                    connection, _ = server.accept()
                    break
                except socket.timeout:
                    continue
            else:
                raise RuntimeError("Python kernel did not start within 15 seconds.")
            self._connection = connection
            self._connection.settimeout(0.1)
            self._buffer.clear()
            hello = json.loads(self._readline())
            if hello != {"type": "ready", "token": token}:
                raise RuntimeError("Python kernel handshake failed.")
        except BaseException:
            self._dispose()
            raise

    def execute(self, source):
        if not isinstance(source, str) or len(source) > MAX_CELL_CHARS:
            raise ValueError("A Python cell must contain at most 100,000 characters.")
        with self._lock:
            try:
                self._start()
                self._request_id += 1
                request_id = self._request_id
                request = json.dumps({"id": request_id, "op": "execute", "source": source},
                                     ensure_ascii=False).encode("utf-8") + b"\n"
                if len(request) > MAX_PROTOCOL_BYTES:
                    raise ValueError("Python cell request is larger than the 4 MB protocol limit.")
                self._connection.sendall(request)
                response = json.loads(self._readline())
                if not isinstance(response, dict) or response.get("id") != request_id or not isinstance(response.get("outputs"), list):
                    raise RuntimeError("Python kernel returned an invalid response.")
                self._execution_count += 1
                response["execution_count"] = self._execution_count
                return response
            except BaseException:
                self._dispose()
                raise

    def restart(self):
        with self._lock:
            self._dispose()
            self._execution_count = 0

    def close(self):
        self.restart()

    def _dispose(self):
        connection, server, process = self._connection, self._server, self._process
        self._connection = self._server = self._process = None
        self._buffer.clear()
        for stream in (connection, server):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
