from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .settings import DB_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


@contextmanager
def _session():
    """Commit on success, roll back on error and ALWAYS close the connection.

    ``with sqlite3.connect(...)`` only manages the transaction; it never closes
    the connection, so every API call used to leak a handle until GC.
    """
    con = connect()
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db() -> None:
    with _session() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                message TEXT NOT NULL DEFAULT '',
                profile TEXT NOT NULL,
                input_path TEXT NOT NULL,
                final_path TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL,
                output_path TEXT,
                technical_score REAL,
                metrics_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_model_results_job ON model_results(job_id);
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                note TEXT NOT NULL DEFAULT '',
                training_consent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(job_id)
            );
            """
        )


def create_job(job_id: str, profile: str, input_path: Path) -> None:
    with _session() as con:
        con.execute(
            "INSERT INTO jobs(id,status,progress,message,profile,input_path,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (job_id, "queued", 0, "Waiting for worker", profile, str(input_path), _now(), _now()),
        )


def update_job(job_id: str, **fields: Any) -> None:
    allowed = {"status", "progress", "message", "final_path", "error"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    updates["updated_at"] = _now()
    sql = ",".join(f"{key}=?" for key in updates)
    with _session() as con:
        con.execute(f"UPDATE jobs SET {sql} WHERE id=?", (*updates.values(), job_id))


def add_model_result(
    job_id: str,
    model_id: str,
    status: str,
    output_path: str | None = None,
    technical_score: float | None = None,
    metrics: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    with _session() as con:
        con.execute(
            """INSERT INTO model_results(job_id,model_id,status,output_path,technical_score,metrics_json,error,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (job_id, model_id, status, output_path, technical_score,
             json.dumps(metrics, ensure_ascii=False) if metrics is not None else None,
             error, _now()),
        )


def get_job(job_id: str) -> dict[str, Any] | None:
    with _session() as con:
        row = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        job = dict(row)
        results = con.execute(
            "SELECT * FROM model_results WHERE job_id=? ORDER BY id ASC", (job_id,)
        ).fetchall()
        job["results"] = []
        for result in results:
            item = dict(result)
            item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
            job["results"].append(item)
        return job


def add_feedback(job_id: str, rating: int, note: str, training_consent: bool) -> None:
    with _session() as con:
        exists = con.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone()
        if exists is None:
            raise ValueError("Job not found")
        con.execute(
            "INSERT INTO feedback(job_id,rating,note,training_consent,created_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(job_id) DO UPDATE SET rating=excluded.rating,note=excluded.note,training_consent=excluded.training_consent,created_at=excluded.created_at",
            (job_id, rating, note[:1000], int(training_consent), _now()),
        )
