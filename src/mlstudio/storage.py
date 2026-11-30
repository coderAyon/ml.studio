"""User-local settings and experiment metadata."""
import json
import os
from pathlib import Path
import sqlite3
from contextlib import closing


def user_directory() -> Path:
    from PySide6.QtCore import QSettings
    chosen = os.environ.get("MLSTUDIO_HOME") or QSettings("MLStudio", "MLStudio").value("storageRoot", "")
    root = Path(chosen).expanduser() if chosen else Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "MLStudio"
    root.mkdir(parents=True, exist_ok=True)
    return root


class Store:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "history.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, algorithm TEXT, result TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS experiment_holdouts (
                experiment_id INTEGER PRIMARY KEY REFERENCES experiments(id) ON DELETE CASCADE,
                predictions TEXT NOT NULL)""")
            db.execute("CREATE TABLE IF NOT EXISTS final_exposures (id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, fingerprint TEXT NOT NULL, split_hash TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS recent_files (kind TEXT, path TEXT, touched INTEGER, PRIMARY KEY(kind,path))")
            db.execute("""CREATE TABLE IF NOT EXISTS saved_models (
                id INTEGER PRIMARY KEY,
                created TEXT DEFAULT CURRENT_TIMESTAMP,
                name TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                target TEXT NOT NULL,
                task TEXT NOT NULL,
                primary_metric TEXT,
                primary_score REAL,
                path TEXT NOT NULL UNIQUE,
                source_kind TEXT NOT NULL DEFAULT 'file',
                experiment_id INTEGER REFERENCES experiments(id) ON DELETE SET NULL)""")

    def remember(self, kind, path):
        from time import time_ns
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO recent_files(kind,path,touched) VALUES (?,?,?)",
                       (kind, str(Path(path).resolve()), time_ns()))
            db.execute("""DELETE FROM recent_files WHERE kind=? AND path NOT IN
                          (SELECT path FROM recent_files WHERE kind=? ORDER BY touched DESC LIMIT 12)""",
                       (kind, kind))

    def recent(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT kind,path FROM recent_files ORDER BY touched DESC").fetchall()
        groups = {}
        for kind, path in rows:
            groups.setdefault(kind, []).append({"path": path, "name": Path(path).name})
        return groups

    def record_final_exposure(self, fingerprint: str, split_hash: str):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO final_exposures(fingerprint,split_hash) VALUES (?,?)", (fingerprint,split_hash))

    def final_exposure_count(self, fingerprint: str) -> int:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("SELECT COUNT(*) FROM final_exposures WHERE fingerprint=?", (fingerprint,)).fetchone()[0]

    def add(self, algorithm: str, result: dict, holdout_predictions=None) -> int:
        payload = json.dumps(result, allow_nan=False)
        evidence = None if holdout_predictions is None else json.dumps(holdout_predictions, allow_nan=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            experiment_id = db.execute(
                "INSERT INTO experiments(algorithm,result) VALUES (?,?)", (algorithm, payload)
            ).lastrowid
            if evidence is not None:
                db.execute("INSERT INTO experiment_holdouts VALUES (?,?)", (experiment_id, evidence))
            return experiment_id

    def holdout_predictions(self, experiment_id: int):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT predictions FROM experiment_holdouts WHERE experiment_id=?",
                             (experiment_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def history(self) -> list:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("SELECT created,algorithm,result FROM experiments ORDER BY id DESC").fetchall()

    def history_with_ids(self) -> list:
        """Return saved experiments with stable identifiers for history actions."""
        with closing(sqlite3.connect(self.path)) as db, db:
            rows = db.execute(
                "SELECT id,created,algorithm,result FROM experiments ORDER BY id DESC"
            ).fetchall()
        return [
            {"id": row_id, "created": created, "algorithm": algorithm, "result": result}
            for row_id, created, algorithm, result in rows
        ]

    def delete_experiment(self, experiment_id: int) -> bool:
        """Delete one saved history entry; does not affect the active session model."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            cursor = db.execute("DELETE FROM experiments WHERE id=?", (experiment_id,))
            return cursor.rowcount == 1

    def register_saved_model(
        self,
        *,
        name: str,
        algorithm: str,
        target: str,
        task: str,
        primary_metric: str | None,
        primary_score: float | None,
        path,
        source_kind: str = "file",
        experiment_id: int | None = None,
    ) -> int:
        """Record a validated .mlmodel bundle in the local model library."""
        resolved = str(Path(path).resolve())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            existing = db.execute(
                "SELECT id, source_kind FROM saved_models WHERE path=?", (resolved,)
            ).fetchone()
            if existing:
                model_id, existing_kind = existing
                kept_kind = existing_kind if source_kind == "auto" else source_kind
                db.execute(
                    """UPDATE saved_models
                       SET name=?, algorithm=?, target=?, task=?, primary_metric=?, primary_score=?,
                           source_kind=?, experiment_id=COALESCE(?, experiment_id),
                           created=CURRENT_TIMESTAMP
                       WHERE id=?""",
                    (name, algorithm, target, task, primary_metric, primary_score, kept_kind, experiment_id, model_id),
                )
                return model_id
            return db.execute(
                """INSERT INTO saved_models
                   (name, algorithm, target, task, primary_metric, primary_score, path, source_kind, experiment_id)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (name, algorithm, target, task, primary_metric, primary_score, resolved, source_kind, experiment_id),
            ).lastrowid

    def saved_models(self) -> list:
        """Return saved model records ordered newest first."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """SELECT id, created, name, algorithm, target, task, primary_metric, primary_score,
                          path, source_kind, experiment_id
                   FROM saved_models
                   ORDER BY id DESC"""
            ).fetchall()
        return [
            {
                "id": row_id,
                "created": created,
                "name": name,
                "algorithm": algorithm,
                "target": target,
                "task": task,
                "primary_metric": primary_metric,
                "primary_score": primary_score,
                "path": path,
                "file_name": Path(path).name,
                "source_kind": source_kind,
                "experiment_id": experiment_id,
                "available": Path(path).is_file(),
            }
            for row_id, created, name, algorithm, target, task, primary_metric, primary_score, path, source_kind, experiment_id in rows
        ]

    def get_saved_model(self, model_id: int):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                """SELECT id, created, name, algorithm, target, task, primary_metric, primary_score,
                          path, source_kind, experiment_id
                   FROM saved_models WHERE id=?""",
                (model_id,),
            ).fetchone()
        if not row:
            return None
        row_id, created, name, algorithm, target, task, primary_metric, primary_score, path, source_kind, experiment_id = row
        return {
            "id": row_id,
            "created": created,
            "name": name,
            "algorithm": algorithm,
            "target": target,
            "task": task,
            "primary_metric": primary_metric,
            "primary_score": primary_score,
            "path": path,
            "file_name": Path(path).name,
            "source_kind": source_kind,
            "experiment_id": experiment_id,
            "available": Path(path).is_file(),
        }

    def saved_model_for_experiment(self, experiment_id: int):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                """SELECT id, path, source_kind FROM saved_models
                   WHERE experiment_id=? ORDER BY id DESC LIMIT 1""",
                (experiment_id,),
            ).fetchone()
        if not row:
            return None
        model_id, path, source_kind = row
        return {"id": model_id, "path": path, "source_kind": source_kind, "available": Path(path).is_file()}

    def update_saved_model_name(self, model_id: int, name: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE saved_models SET name=? WHERE id=?", (name, model_id))

    def delete_saved_model(self, model_id: int) -> bool:
        managed_root = (self.path.parent / "saved_models").resolve()
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute(
                "SELECT path, source_kind FROM saved_models WHERE id=?", (model_id,)
            ).fetchone()
            if not row:
                return False
            path, source_kind = row
            cursor = db.execute("DELETE FROM saved_models WHERE id=?", (model_id,))
            deleted = cursor.rowcount == 1
        if deleted and source_kind == "auto":
            target_path = Path(path).resolve()
            if target_path.parent == managed_root:
                target_path.unlink(missing_ok=True)
        return deleted
