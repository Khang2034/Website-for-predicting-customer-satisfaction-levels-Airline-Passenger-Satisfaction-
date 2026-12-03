# -*- coding: utf-8 -*-
"""
auth.py - Dang ky, dang nhap, phan quyen

Dung session co san cua Flask va ham bam mat khau cua Werkzeug (di kem Flask),
nen KHONG phai cai them thu vien nao.

Hai vai tro:
    quan_tri   (admin) - xem lich su cua tat ca nguoi dung, quan ly tai khoan
                         (doi vai tro, xoa tai khoan)
    nhan_vien  (user)  - chi xem duoc lich su cua chinh minh
Moi nguoi dung deu tu doi duoc mat khau cua minh.

Tai khoan dau tien dang ky se tu dong la quan_tri.
"""

from pathlib import Path
from functools import wraps
import os
import re
import secrets

from flask import session, redirect, url_for, flash, request
from werkzeug.security import generate_password_hash, check_password_hash

from app import database as db

ROOT = Path(__file__).resolve().parents[1]   # goc du an

VAI_TRO = {"quan_tri": "Quản trị", "nhan_vien": "Nhân viên"}
MIN_PASS = 6
RE_USER = re.compile(r"^[A-Za-z0-9_.]{3,32}$")


# ----------------------------------------------------------------------
# KHOA KY SESSION
# ----------------------------------------------------------------------
def lay_secret_key():
    """Lay SECRET_KEY theo thu tu: bien moi truong -> file da luu -> sinh moi.

    Khong viet cung khoa vao ma nguon: khoa lo thi nguoi khac gia mao duoc
    cookie dang nhap.
    """
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    d = ROOT / "instance"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "secret_key"
    if f.exists():
        return f.read_text().strip()
    key = secrets.token_hex(32)
    f.write_text(key)
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    return key


def cau_hinh(app):
    """Gan cau hinh bao mat cho ung dung Flask."""
    app.secret_key = lay_secret_key()
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,    # JavaScript khong doc duoc cookie
        SESSION_COOKIE_SAMESITE="Lax",   # han che tan cong CSRF co ban
        PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
    )
    # Khi chay that qua HTTPS, bat them dong duoi day:
    # app.config["SESSION_COOKIE_SECURE"] = True


# ----------------------------------------------------------------------
# DANG KY / DANG NHAP
# ----------------------------------------------------------------------
def kiem_tra_dang_ky(username, password, password2):
    """Tra ve danh sach loi (rong = hop le)."""
    loi = []
    if not RE_USER.match(username or ""):
        loi.append("Tên đăng nhập 3–32 ký tự, chỉ gồm chữ, số, dấu chấm và gạch dưới.")
    if len(password or "") < MIN_PASS:
        loi.append("Mật khẩu phải có ít nhất %d ký tự." % MIN_PASS)
    if password != password2:
        loi.append("Hai lần nhập mật khẩu không khớp.")
    elif db.tim_user(username):
        loi.append("Tên đăng nhập này đã có người dùng.")
    return loi


def dang_ky(username, password):
    """Tao tai khoan. Nguoi dau tien lam quan tri. Tra ve (user_id, role)."""
    role = "quan_tri" if db.dem_users() == 0 else "nhan_vien"
    uid = db.tao_user(username, generate_password_hash(password), role)
    return uid, role


def kiem_tra_doi_mat_khau(user, cu, moi, moi2):
    """Tra ve danh sach loi (rong = hop le)."""
    loi = []
    if not check_password_hash(user["password_hash"], cu or ""):
        loi.append("Mật khẩu hiện tại không đúng.")
    if len(moi or "") < MIN_PASS:
        loi.append("Mật khẩu mới phải có ít nhất %d ký tự." % MIN_PASS)
    if moi != moi2:
        loi.append("Hai lần nhập mật khẩu mới không khớp.")
    elif moi and moi == cu:
        loi.append("Mật khẩu mới phải khác mật khẩu hiện tại.")
    return loi


def doi_mat_khau(user_id, moi):
    db.doi_mat_khau(user_id, generate_password_hash(moi))


def dang_nhap(username, password):
    """Kiem tra dang nhap. Tra ve dict user hoac None.

    Khong phan biet 'sai ten' va 'sai mat khau' trong thong bao loi, tranh
    de lo tai khoan nao co that.
    """
    u = db.tim_user(username or "")
    if u and check_password_hash(u["password_hash"], password or ""):
        return u
    return None


def ghi_session(user):
    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session.permanent = True


def thoat():
    session.clear()


# ----------------------------------------------------------------------
# TRUY VAN NGUOI DUNG HIEN TAI
# ----------------------------------------------------------------------
def nguoi_dung():
    """Dict nguoi dung dang dang nhap, hoac None."""
    uid = session.get("user_id")
    if uid is None:
        return None
    u = db.tim_user_id(uid)
    if u is None:              # tai khoan da bi xoa -> huy session
        session.clear()
        return None
    return u


def la_quan_tri():
    u = nguoi_dung()
    return bool(u and u["role"] == "quan_tri")


# ----------------------------------------------------------------------
# DECORATOR BAO VE ROUTE
# ----------------------------------------------------------------------
def can_dang_nhap(f):
    """Bat buoc dang nhap moi vao duoc."""
    @wraps(f)
    def wrapper(*a, **kw):
        if nguoi_dung() is None:
            flash("Vui lòng đăng nhập để tiếp tục.", "warn")
            return redirect(url_for("trang_dang_nhap", next=request.path))
        return f(*a, **kw)
    return wrapper


def can_quan_tri(f):
    """Chi quan tri moi vao duoc."""
    @wraps(f)
    def wrapper(*a, **kw):
        u = nguoi_dung()
        if u is None:
            flash("Vui lòng đăng nhập để tiếp tục.", "warn")
            return redirect(url_for("trang_dang_nhap", next=request.path))
        if u["role"] != "quan_tri":
            flash("Chức năng này chỉ dành cho tài khoản quản trị.", "warn")
            return redirect(url_for("index"))
        return f(*a, **kw)
    return wrapper


def duong_dan_an_toan(dich, mac_dinh="/"):
    """Chi cho phep chuyen huong trong noi bo, chan open redirect."""
    if dich and dich.startswith("/") and not dich.startswith("//"):
        return dich
    return mac_dinh
