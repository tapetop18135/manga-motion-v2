"""SQLite job store. Jobs survive ComfyUI and backend restarts (ComfyUI's own history does not)."""
import json
import sqlite3
import threading
import time

from .config import DB_PATH

_lock = threading.Lock()
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row
_conn.executescript(
    """
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        mode TEXT NOT NULL,             -- i2v | flf
        status TEXT NOT NULL,           -- queued | running | done | error | cancelled
        params TEXT NOT NULL,           -- json: prompt, negative, width, height, length, steps, seed, shift, lora, fps
        inputs TEXT NOT NULL,           -- json: {"a": file in inputs/, "b": ...}
        prompt_id TEXT,
        output TEXT,                    -- path relative to outputs/
        error TEXT,
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        peak_vram REAL,                 -- GiB
        peak_ram REAL,                  -- GiB (whole machine)
        stages TEXT,                    -- json: [{"name","secs"}]
        refs TEXT                       -- json: [{"role": first|last|prompt|settings|seed, "from": job id, "note"}]
    );
    CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);   -- e.g. the form draft
    """
)
_cols = [r[1] for r in _conn.execute("PRAGMA table_info(jobs)")]
if "refs" not in _cols:      # migrate DBs made before refs existed
    _conn.execute("ALTER TABLE jobs ADD COLUMN refs TEXT")
if "metrics" not in _cols:   # motion metrics + verdict (app/motion.py)
    _conn.execute("ALTER TABLE jobs ADD COLUMN metrics TEXT")
    _conn.commit()
_JSON = ("params", "inputs", "stages", "refs", "metrics")


def _row(r):
    if r is None:
        return None
    d = dict(r)
    for k in _JSON:
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def create(mode: str, params: dict, inputs: dict, refs: list | None = None) -> dict:
    with _lock:
        cur = _conn.execute(
            "INSERT INTO jobs(mode,status,params,inputs,created_at,refs) VALUES(?,?,?,?,?,?)",
            (mode, "queued", json.dumps(params, ensure_ascii=False), json.dumps(inputs), time.time(), json.dumps(refs or [])),
        )
        _conn.commit()
        return get(cur.lastrowid)


def get(job_id: int) -> dict | None:
    return _row(_conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def list_jobs(limit: int = 200) -> list[dict]:
    return [_row(r) for r in _conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]


def update(job_id: int, **fields) -> dict:
    if fields:
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = [json.dumps(v, ensure_ascii=False) if k in _JSON and v is not None else v for k, v in fields.items()]
        with _lock:
            _conn.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*vals, job_id))
            _conn.commit()
    return get(job_id)


def delete(job_id: int) -> None:
    with _lock:
        _conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        _conn.commit()


def next_queued() -> dict | None:
    return _row(_conn.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone())


def count(status: str) -> int:
    return _conn.execute("SELECT COUNT(*) FROM jobs WHERE status=?", (status,)).fetchone()[0]


def mark_interrupted_on_startup() -> None:
    """A job left 'running' means the backend died mid-job; its ComfyUI prompt is gone or orphaned."""
    with _lock:
        _conn.execute(
            "UPDATE jobs SET status='error', error=?, finished_at=? WHERE status='running'",
            ("ระบบถูกปิดระหว่างทำงานนี้ — กดลองใหม่ได้", time.time()),
        )
        _conn.commit()


def eta_seconds(params: dict) -> float | None:
    """Average duration of recent finished jobs with the same frames/steps and similar pixel count."""
    area = params["width"] * params["height"]
    rows = _conn.execute(
        "SELECT params, started_at, finished_at FROM jobs WHERE status='done' AND started_at IS NOT NULL "
        "ORDER BY id DESC LIMIT 60"
    ).fetchall()
    durs = []
    for r in rows:
        p = json.loads(r["params"])
        if p.get("length") == params["length"] and p.get("steps") == params["steps"]:
            a = p["width"] * p["height"]
            if 0.8 <= a / area <= 1.25:
                durs.append(r["finished_at"] - r["started_at"])
        if len(durs) >= 5:
            break
    return sum(durs) / len(durs) if durs else None


def kv_get(key: str):
    r = _conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else None


def kv_set(key: str, value) -> None:
    with _lock:
        if value is None:
            _conn.execute("DELETE FROM kv WHERE key=?", (key,))
        else:
            _conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                          (key, json.dumps(value, ensure_ascii=False)))
        _conn.commit()
