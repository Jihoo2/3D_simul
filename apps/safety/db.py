"""경보 저장소 (SQLite). 표 하나: alarms. 열 설명은 docs/PIPELINES.md '저장 구조'."""
import sqlite3

from apps.safety.config import DB_PATH

SCHEMA = """CREATE TABLE IF NOT EXISTS alarms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL, source TEXT, person INTEGER, level TEXT NOT NULL,
    floor_sec REAL DEFAULT 0, fall_score REAL, floor_score REAL, clip TEXT,
    ack_at TEXT, ack_by TEXT, verdict TEXT, reason TEXT, note TEXT, verdict_at TEXT)"""
FILTER_COLUMNS = ("level", "source")


def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with connect() as con:
        con.execute(SCHEMA)
        if "recovered_at" not in [r["name"] for r in con.execute("PRAGMA table_info(alarms)")]:   # 예전 DB에 열 추가
            con.execute("ALTER TABLE alarms ADD COLUMN recovered_at TEXT")


def where_clause(filters, verdict):
    parts, args = [], []
    for col in FILTER_COLUMNS:
        if filters.get(col):
            parts.append(f"{col} = ?")
            args.append(filters[col])
    if verdict == "pending":
        parts.append("verdict IS NULL")
    elif verdict:
        parts.append("verdict = ?")
        args.append(verdict)
    return (" WHERE " + " AND ".join(parts) if parts else ""), args


def list_alarms(level=None, source=None, verdict=None):
    where, args = where_clause({"level": level, "source": source}, verdict)
    with connect() as con:
        return [dict(r) for r in con.execute(f"SELECT * FROM alarms{where} ORDER BY id DESC", args)]


def stats():
    with connect() as con:
        r = con.execute("SELECT SUM(level = 'urgent') AS urgent, SUM(level = 'fall') AS fall, SUM(level = 'floor') AS floor, "
                        "SUM(verdict IS NULL) AS pending, SUM(verdict = 'tp') AS tp, "
                        "SUM(verdict = 'fp') AS fp FROM alarms").fetchone()
    d = {k: (r[k] or 0) for k in r.keys()}
    judged = d["tp"] + d["fp"]
    d["precision"] = round(d["tp"] / judged, 3) if judged else None
    return d


def insert_alarm(time, source, person, level):
    with connect() as con:
        cur = con.execute("INSERT INTO alarms (time, source, person, level) VALUES (?, ?, ?, ?)",
                          (time, source, person, level))
        return cur.lastrowid


def insert_alarm(time, source, person, level):
    with connect() as con:
        cur = con.execute("INSERT INTO alarms (time, source, person, level) VALUES (?, ?, ?, ?)",
                          (time, source, person, level))
        return cur.lastrowid


UPDATABLE = {"floor_sec", "fall_score", "floor_score", "clip", "ack_at", "ack_by",
             "verdict", "reason", "note", "verdict_at", "recovered_at"}


def update(alarm_id, **cols):
    cols = {k: v for k, v in cols.items() if k in UPDATABLE}
    sets = ", ".join(f"{k} = ?" for k in cols)
    with connect() as con:
        con.execute(f"UPDATE alarms SET {sets} WHERE id = ?", (*cols.values(), alarm_id))


def get_alarm(alarm_id):
    with connect() as con:
        row = con.execute("SELECT * FROM alarms WHERE id = ?", (alarm_id,)).fetchone()
    return dict(row) if row else None
