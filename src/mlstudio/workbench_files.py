"""Versioned workbench documents that contain settings and graph structure."""
import json
from pathlib import Path
from uuid import uuid4

from PySide6.QtWidgets import QFileDialog

from .dataset_recipe import validate_recipe


def read_document(path, kind):
    source = Path(path)
    if source.stat().st_size > 2_000_000:
        raise ValueError("The workbench document exceeds 2 MB.")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"kind", "version", "content"} or (
        payload["kind"] != kind or type(payload["version"]) is not int or payload["version"] != 1
    ):
        raise ValueError(f"Choose an ML Studio {kind} document, version 1.")
    return payload["content"]


def write_document(path, kind, content):
    destination = Path(path)
    temporary = destination.with_name(destination.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps({"kind": kind, "version": 1, "content": content},
                                         indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def portable_graph(content):
    from .flow_engine import validate_flow
    graph = validate_flow(content)
    for node in graph.nodes.values():
        # A graph definition can be shared without disclosing source paths or loading
        # arbitrary local files. Such nodes ask for a dataset when reopened.
        if node["type"] == "Dataset" and node.get("params", {}).get("source") == "file":
            node["params"] = {}
    return {"nodes": graph.nodes, "edges": graph.edges}


def open_recent(bridge, data):
    controller = bridge.controller
    kind, path = data.get("kind"), data.get("path")
    if kind not in ("dataset", "model", "project", "workflow") or not any(
        item["path"] == path for item in controller.store.recent().get(kind, [])
    ):
        raise ValueError("Choose a file from Home.")
    if not Path(path).is_file():
        raise ValueError("This recent file was moved or removed. Open it from its new location.")
    if kind == "dataset":
        controller.import_csv(path=path)
    elif kind == "model":
        controller.load_model(path=path)
    elif kind == "project":
        controller.load_project(path)
    else:
        load_workflow(bridge, path)


def load_workflow(bridge, path):
    from .flow_engine import validate_flow
    controller = bridge.controller
    payload = portable_graph(read_document(path, "workflow"))
    controller.canvas.restore(validate_flow(payload))
    controller.workflow_sources = {}
    bridge.flow.source_cache.clear()
    controller.store.remember("workflow", path)


def document_command(bridge, action, data):
    controller = bridge.controller
    kind = "recipe" if action.startswith("recipe_") else "workflow"
    writing = action.endswith("_save")
    label = "Preprocessing recipe" if kind == "recipe" else "Workflow definition"
    if writing:
        content = (validate_recipe(data.get("steps")) if kind == "recipe" else
                   portable_graph({"nodes": controller.canvas.graph.nodes, "edges": controller.canvas.graph.edges}))
        path, _ = QFileDialog.getSaveFileName(bridge.parent(), "Save " + label.lower(),
                                              kind + ".mlstudio.json", "ML Studio JSON (*.json)")
        if path:
            controller.protect_output(path)
            write_document(path, kind, content)
            if kind == "workflow":
                controller.store.remember(kind, path)
            bridge.announce(label + " saved.")
    else:
        path, _ = QFileDialog.getOpenFileName(bridge.parent(), "Open " + label.lower(),
                                              "", "ML Studio JSON (*.json)")
        if path and kind == "recipe":
            bridge.loaded_recipe = {"token": uuid4().hex, "steps": validate_recipe(read_document(path, kind))}
        elif path:
            load_workflow(bridge, path)
