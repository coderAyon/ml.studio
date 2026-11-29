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
