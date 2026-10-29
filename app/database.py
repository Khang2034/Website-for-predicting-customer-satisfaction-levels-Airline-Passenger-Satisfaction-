# -*- coding: utf-8 -*-
"""
database.py - Luu lich su du doan bang SQLite

Dung sqlite3 co san trong Python, khong can cai them thu vien nao.

Hai bang:
    predictions  - moi lan du doan ghi mot dong
    users        - tai khoan (chua dung o dot nay, chuan bi cho phan dang nhap)

Cach dung trong server.py:
    import database as db
    db.init_db()                                  # goi mot lan luc khoi dong
    db.save_prediction(inputs=row, proba=p, ...)  # sau moi lan du doan
    rows, total = db.get_predictions(page=1)      # cho trang lich su
"""

from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import sqlite3

# ----------------------------------------------------------------------
# VI TRI FILE DATABASE
# Luon dat o instance/ tai goc du an (database.py nam trong app/).
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]


def _db_path():
    d = ROOT / "instance"
    d.mkdir(parents=True, exist_ok=True)
    return d / "app.db"


DB_PATH = _db_path()
TZ = timezone(timedelta(hours=7))          # gio Viet Nam


def connect():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


# ----------------------------------------------------------------------
# TAO BANG
# ----------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'nhan_vien',
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    user_id     INTEGER REFERENCES users(id) ON DELETE SET NULL,
    source      TEXT    NOT NULL DEFAULT 'web',
    inputs      TEXT    NOT NULL,
    proba       REAL    NOT NULL,
    label       TEXT    NOT NULL,
    threshold   REAL    NOT NULL,
    model_name  TEXT
);

CREATE INDEX IF NOT EXISTS idx_pred_time  ON predictions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label);
"""


def init_db():
    """Tao bang neu chua co. Goi mot lan khi khoi dong ung dung."""
    with connect() as con:
        con.executescript(SCHEMA)
    return DB_PATH


# ----------------------------------------------------------------------
# GHI
# ----------------------------------------------------------------------
def save_prediction(inputs, proba, label, threshold,
                    model_name=None, source="web", user_id=None):
    """Ghi mot lan du doan. Tra ve id vua tao.

    inputs: dict cac gia tri dau vao (se luu dang JSON)
    """
    now = datetime.now(TZ).isoformat(timespec="seconds")
    with connect() as con:
        cur = con.execute(
            """INSERT INTO predictions
               (created_at, user_id, source, inputs, proba, label, threshold, model_name)
               VALUES (?,?,?,?,?,?,?,?)""",
            (now, user_id, source,
             json.dumps(inputs, ensure_ascii=False, default=str),
             float(proba), str(label), float(threshold), model_name))
        return cur.lastrowid


# ----------------------------------------------------------------------
# DOC
# ----------------------------------------------------------------------
PAGE_SIZE = 20


def get_predictions(page=1, per_page=PAGE_SIZE, label=None, source=None):
    """Lay mot trang lich su. Tra ve (danh_sach, tong_so).

    Moi phan tu la dict da giai ma cot inputs tu JSON.
    """
    page = max(1, int(page))
    where, args = [], []
    if label:
        where.append("label = ?")
        args.append(label)
    if source:
        where.append("source = ?")
        args.append(source)
    cond = ("WHERE " + " AND ".join(where)) if where else ""

    with connect() as con:
        total = con.execute(
            "SELECT COUNT(*) FROM predictions %s" % cond, args).fetchone()[0]
        rows = con.execute(
            """SELECT * FROM predictions %s
               ORDER BY id DESC LIMIT ? OFFSET ?""" % cond,
            args + [per_page, (page - 1) * per_page]).fetchall()

    out = []
    for r in rows:
        d = dict(r)
        try:
            d["inputs"] = json.loads(d["inputs"])
        except (ValueError, TypeError):
            d["inputs"] = {}
        d["percent"] = round(d["proba"] * 100, 1)
        d["thoi_gian"] = d["created_at"][:19].replace("T", " ")
        out.append(d)
    return out, total


def get_prediction(pred_id):
    """Lay chi tiet mot ban ghi theo id."""
    rows, _ = get_predictions(page=1, per_page=1)
    with connect() as con:
        r = con.execute("SELECT * FROM predictions WHERE id = ?",
                        (pred_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    try:
        d["inputs"] = json.loads(d["inputs"])
    except (ValueError, TypeError):
        d["inputs"] = {}
    d["percent"] = round(d["proba"] * 100, 1)
    d["thoi_gian"] = d["created_at"][:19].replace("T", " ")
    return d


# ----------------------------------------------------------------------
# THONG KE  (dung cho trang thong ke o dot sau)
# ----------------------------------------------------------------------
def summary():
    """Vai con so tong quan ve lich su du doan."""
    with connect() as con:
        total = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        if total == 0:
            return {"total": 0, "theo_nhan": {}, "theo_ngay": [],
                    "proba_tb": None, "theo_nguon": {}}
        theo_nhan = {r["label"]: r["n"] for r in con.execute(
            "SELECT label, COUNT(*) n FROM predictions GROUP BY label")}
        theo_nguon = {r["source"]: r["n"] for r in con.execute(
            "SELECT source, COUNT(*) n FROM predictions GROUP BY source")}
        theo_ngay = [dict(r) for r in con.execute(
            """SELECT substr(created_at,1,10) ngay, COUNT(*) n
               FROM predictions GROUP BY ngay ORDER BY ngay DESC LIMIT 30""")]
        proba_tb = con.execute("SELECT AVG(proba) FROM predictions").fetchone()[0]
    return {"total": total, "theo_nhan": theo_nhan, "theo_nguon": theo_nguon,
            "theo_ngay": list(reversed(theo_ngay)), "proba_tb": proba_tb}


def xoa_het():
    """Xoa toan bo lich su. Dung khi can lam sach du lieu thu nghiem."""
    with connect() as con:
        con.execute("DELETE FROM predictions")
    return True


if __name__ == "__main__":
    p = init_db()
    print("Da tao database tai:", p)
    s = summary()
    print("So ban ghi hien co:", s["total"])
