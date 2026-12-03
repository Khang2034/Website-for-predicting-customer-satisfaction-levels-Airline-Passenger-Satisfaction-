# -*- coding: utf-8 -*-
"""
database.py - Luu lich su du doan bang SQLite

Dung sqlite3 co san trong Python, khong can cai them thu vien nao.

Hai bang:
    predictions  - moi lan du doan ghi mot dong
    users        - tai khoan (chua dung o dot nay, chuan bi cho phan dang nhap)

Cach dung trong server.py:
    from app import database as db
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


def get_predictions(page=1, per_page=PAGE_SIZE, label=None, source=None,
                    user_id=None):
    """Lay mot trang lich su. Tra ve (danh_sach, tong_so).

    user_id: neu truyen vao thi chi lay ban ghi cua nguoi do (dung cho
             tai khoan nhan vien chi duoc xem lich su cua minh).
    Moi phan tu la dict da giai ma cot inputs tu JSON.
    """
    page = max(1, int(page))
    where, args = [], []
    if label:
        where.append("p.label = ?")
        args.append(label)
    if source:
        where.append("p.source = ?")
        args.append(source)
    if user_id is not None:
        where.append("p.user_id = ?")
        args.append(user_id)
    cond = ("WHERE " + " AND ".join(where)) if where else ""

    with connect() as con:
        total = con.execute(
            "SELECT COUNT(*) FROM predictions p %s" % cond, args).fetchone()[0]
        rows = con.execute(
            """SELECT p.*, u.username FROM predictions p
               LEFT JOIN users u ON u.id = p.user_id %s
               ORDER BY p.id DESC LIMIT ? OFFSET ?""" % cond,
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
        d["nguoi_dung"] = d.get("username") or "—"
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
def summary(user_id=None):
    """Vai con so tong quan ve lich su du doan.

    user_id: gioi han trong pham vi mot nguoi dung (None = toan bo he thong).
    """
    cond, args = ("WHERE user_id = ?", [user_id]) if user_id is not None else ("", [])
    with connect() as con:
        total = con.execute(
            "SELECT COUNT(*) FROM predictions %s" % cond, args).fetchone()[0]
        if total == 0:
            return {"total": 0, "theo_nhan": {}, "theo_ngay": [],
                    "proba_tb": None, "theo_nguon": {}}
        theo_nhan = {r["label"]: r["n"] for r in con.execute(
            "SELECT label, COUNT(*) n FROM predictions %s GROUP BY label" % cond, args)}
        theo_nguon = {r["source"]: r["n"] for r in con.execute(
            "SELECT source, COUNT(*) n FROM predictions %s GROUP BY source" % cond, args)}
        theo_ngay = [dict(r) for r in con.execute(
            """SELECT substr(created_at,1,10) ngay, COUNT(*) n
               FROM predictions %s GROUP BY ngay
               ORDER BY ngay DESC LIMIT 30""" % cond, args)]
        proba_tb = con.execute(
            "SELECT AVG(proba) FROM predictions %s" % cond, args).fetchone()[0]
    return {"total": total, "theo_nhan": theo_nhan, "theo_nguon": theo_nguon,
            "theo_ngay": list(reversed(theo_ngay)), "proba_tb": proba_tb}


# ----------------------------------------------------------------------
# TAI KHOAN
# ----------------------------------------------------------------------
def dem_users():
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def tao_user(username, password_hash, role="nhan_vien"):
    """Tao tai khoan moi. Tra ve id, hoac None neu username da ton tai."""
    now = datetime.now(TZ).isoformat(timespec="seconds")
    try:
        with connect() as con:
            cur = con.execute(
                """INSERT INTO users (username, password_hash, role, created_at)
                   VALUES (?,?,?,?)""", (username, password_hash, role, now))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def tim_user(username):
    with connect() as con:
        r = con.execute("SELECT * FROM users WHERE username = ?",
                        (username,)).fetchone()
    return dict(r) if r else None


def tim_user_id(user_id):
    with connect() as con:
        r = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(r) if r else None


def danh_sach_users():
    with connect() as con:
        return [dict(r) for r in con.execute(
            """SELECT u.id, u.username, u.role, u.created_at,
                      (SELECT COUNT(*) FROM predictions p WHERE p.user_id = u.id) so_lan
               FROM users u ORDER BY u.id""")]


def doi_mat_khau(user_id, password_hash):
    """Cap nhat mat khau (da bam) cho mot tai khoan."""
    with connect() as con:
        con.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                    (password_hash, user_id))


def doi_vai_tro(user_id, role):
    with connect() as con:
        con.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def dem_quan_tri():
    with connect() as con:
        return con.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'quan_tri'").fetchone()[0]


def xoa_user(user_id):
    """Xoa tai khoan. Lich su cua nguoi do van giu, user_id chuyen thanh NULL."""
    with connect() as con:
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))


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
