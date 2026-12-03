# -*- coding: utf-8 -*-
"""
server.py - Web du doan do hai long khach hang (Flask)

Cau truc thu muc:
    do an 2/
        run.py                    <- diem khoi chay: python run.py
        app/server.py             <- tep nay
        app/database.py, app/auth.py
        app/templates/, app/static/
        models/model.joblib       <- do ml/train_model.py tao ra
        models/model_meta.json    <- do ml/train_model.py tao ra
        data/raw/test.csv         <- dung cho nut "Thu mau tu tap test"

Chay:
    python run.py
Roi mo trinh duyet: http://127.0.0.1:5000
"""

from pathlib import Path
import io
import json

import numpy as np
import pandas as pd
import joblib
from flask import (Flask, render_template, request, jsonify, redirect,
                   url_for, flash, session, Response)

from app import database as db
from app import auth

ROOT = Path(__file__).resolve().parents[1]   # goc du an

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024   # chan file/post qua lon
auth.cau_hinh(app)                                    # secret key, cookie an toan

MAX_DONG_CSV = 30000       # gioi han so dong moi lan (du cho ca test.csv 25.976 dong)

# Ket qua du doan hang loat gan nhat cua TUNG nguoi dung, cho tai ve.
# Luu trong bo nho nen mat khi khoi dong lai server - chap nhan duoc voi
# pham vi do an; neu can ben vung thi ghi ra file trong instance/.
KET_QUA_CSV = {}

# ----------------------------------------------------------------------
# NAP MODEL MOT LAN DUY NHAT (cap module, khong nam trong ham)
# Neu dat joblib.load ben trong ham view, moi request se doc lai tu o dia.
# ----------------------------------------------------------------------
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"
MAU_TEST_PATH = ROOT / "data" / "raw" / "test.csv"

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise SystemExit(
        "Thieu models/model.joblib hoac models/model_meta.json.\n"
        "Chay 'python ml/train_model.py' truoc roi moi chay web."
    )

MODEL = joblib.load(MODEL_PATH)
META = json.loads(META_PATH.read_text(encoding="utf-8"))

# Tao bang trong SQLite neu chua co (chi chay mot lan luc khoi dong)
DB_FILE = db.init_db()

FEATURES = META["feature_order"]
NUM_COLS = set(META["numeric_columns"])
CAT_COLS = set(META["categorical_columns"])
SURVEY_COLS = set(META["survey_columns"])
CHOICES = META["categorical_choices"]
RANGES = META["numeric_ranges"]
THRESHOLD = META["threshold"]
POSITIVE = META["positive_class"]        # "neutral or dissatisfied"
NEGATIVE = META["negative_class"]        # "satisfied"
METRICS = META["metrics_on_test"]
TOP_FEATURES = [f["name"] for f in META["top_features"]]
TARGET = META["target"]                  # "satisfaction"

# Tap test (co nhan that) cho nut "Thu mau tu tap test".
# Nap mot lan; thieu tep thi nut bi an, web van chay binh thuong.
MAU_TEST = (pd.read_csv(MAU_TEST_PATH, encoding="utf-8-sig")
            if MAU_TEST_PATH.exists() else None)

# vi tri cot xac suat cua lop duong (1) trong predict_proba
POS_IDX = list(MODEL.classes_).index(1)

# ----------------------------------------------------------------------
# NHAN TIENG VIET
# ----------------------------------------------------------------------
LABELS = {
    "Gender": "Giới tính",
    "Customer Type": "Loại khách hàng",
    "Age": "Tuổi",
    "Type of Travel": "Mục đích chuyến bay",
    "Class": "Hạng vé",
    "Flight Distance": "Quãng đường bay (km)",
    "Inflight wifi service": "Wifi trên máy bay",
    "Departure/Arrival time convenient": "Giờ bay thuận tiện",
    "Ease of Online booking": "Đặt vé online dễ dàng",
    "Gate location": "Vị trí cổng ra máy bay",
    "Food and drink": "Đồ ăn và thức uống",
    "Online boarding": "Thủ tục lên máy bay online",
    "Seat comfort": "Độ thoải mái của ghế",
    "Inflight entertainment": "Giải trí trên máy bay",
    "On-board service": "Phục vụ trên máy bay",
    "Leg room service": "Khoảng để chân",
    "Baggage handling": "Xử lý hành lý",
    "Checkin service": "Dịch vụ check-in",
    "Inflight service": "Dịch vụ trong chuyến bay",
    "Cleanliness": "Vệ sinh",
    "Departure Delay in Minutes": "Trễ giờ khởi hành (phút)",
    "Arrival Delay in Minutes": "Trễ giờ đến (phút)",
}

VALUE_LABELS = {
    "Female": "Nữ",
    "Male": "Nam",
    "Loyal Customer": "Khách quen",
    "disloyal Customer": "Khách vãng lai",
    "Business travel": "Công tác",
    "Personal Travel": "Cá nhân",
    "Business": "Thương gia",
    "Eco": "Phổ thông",
    "Eco Plus": "Phổ thông đặc biệt",
}

# 0 trong bo du lieu nay nghia la "khong ap dung", khong phai "te nhat"
SURVEY_OPTIONS = [
    ("", "— chưa đánh giá —"),
    ("0", "0 — không áp dụng"),
    ("1", "1 — rất tệ"),
    ("2", "2 — tệ"),
    ("3", "3 — trung bình"),
    ("4", "4 — tốt"),
    ("5", "5 — rất tốt"),
]

# gioi han hop ly cho tung cot so (rong hon du lieu train mot chut)
HARD_LIMITS = {
    "Age": (0, 120),
    "Flight Distance": (0, 20000),
    "Departure Delay in Minutes": (0, 10000),
    "Arrival Delay in Minutes": (0, 10000),
}


def vn(col):
    return LABELS.get(col, col)


def vn_val(v):
    return VALUE_LABELS.get(v, v)


def build_fields():
    """Sinh mo ta form tu model_meta.json - them/bot cot khong phai sua HTML."""
    fields = []
    for col in FEATURES:
        f = {"name": col, "label": vn(col), "important": col in TOP_FEATURES[:4]}
        if col in CAT_COLS:
            f["kind"] = "select"
            f["options"] = [(v, vn_val(v)) for v in CHOICES[col]]
        elif col in SURVEY_COLS:
            f["kind"] = "rating"
            f["options"] = SURVEY_OPTIONS
            f["default"] = str(int(RANGES[col]["median"]))
        else:
            r = RANGES[col]
            lo, hi = HARD_LIMITS.get(col, (r["min"], r["max"]))
            f["kind"] = "number"
            f["min"], f["max"] = lo, hi
            f["placeholder"] = "vd: %g" % r["median"]
            f["hint"] = "dữ liệu huấn luyện: %g – %g" % (r["min"], r["max"])
        fields.append(f)
    return fields


FIELDS = build_fields()


def parse_input(src):
    """Doc du lieu tu form/JSON -> (row, errors).

    O trong duoc phep: de None, pipeline da co san buoc imputer xu ly.
    """
    row, errors = {}, []
    for col in FEATURES:
        raw = src.get(col, "")
        raw = "" if raw is None else str(raw).strip()

        if raw == "":
            row[col] = None
            continue

        if col in CAT_COLS:
            if raw not in CHOICES[col]:
                errors.append("%s: giá trị '%s' không hợp lệ." % (vn(col), raw))
                row[col] = None
            else:
                row[col] = raw
            continue

        try:
            val = float(raw.replace(",", "."))
        except ValueError:
            errors.append("%s: '%s' không phải là số." % (vn(col), raw))
            row[col] = None
            continue

        if col in SURVEY_COLS:
            if val != int(val) or not (0 <= val <= 5):
                errors.append("%s: chỉ nhận số nguyên từ 0 đến 5." % vn(col))
                row[col] = None
                continue
            val = int(val)
        else:
            lo, hi = HARD_LIMITS.get(col, (float("-inf"), float("inf")))
            if not (lo <= val <= hi):
                errors.append("%s: phải nằm trong khoảng %g – %g." % (vn(col), lo, hi))
                row[col] = None
                continue
        row[col] = val
    return row, errors


def predict(row):
    """Du doan. Cot duoc chon THEO TEN va dung thu tu feature_order."""
    X = pd.DataFrame([row], columns=FEATURES)
    # O trong duoc luu la None. SimpleImputer chi coi NaN la thieu, con None
    # bi OneHotEncoder coi la gia tri la (ma hoa toan 0 = nhom tham chieu).
    # Doi None -> NaN de cot chu duoc dien gia tri pho bien nhat dung nhu thiet ke.
    X = X.astype(object).where(X.notna(), np.nan)
    proba = float(MODEL.predict_proba(X)[0][POS_IDX])
    label = POSITIVE if proba >= THRESHOLD else NEGATIVE
    return proba, label


def predict_nhieu(df):
    """Du doan cho nhieu dong cung luc. Tra ve (proba array, label array)."""
    X = df.reindex(columns=FEATURES)
    proba = MODEL.predict_proba(X)[:, POS_IDX]
    label = np.where(proba >= THRESHOLD, POSITIVE, NEGATIVE)
    return proba, label


def tao_ket_qua(row, proba, label):
    """Gom ket qua du doan thanh dict cho template index.html."""
    return {
        "proba": proba,
        "percent": round(proba * 100, 1),
        "label": label,
        "is_negative": label == POSITIVE,
        "text": ("Nhiều khả năng KHÔNG hài lòng" if label == POSITIVE
                 else "Nhiều khả năng HÀI LÒNG"),
        "suggestions": suggestions(row),
    }


def ghi_lich_su(row, proba, label, source):
    try:
        db.save_prediction(inputs=row, proba=proba, label=label,
                           threshold=THRESHOLD, model_name=META["model"],
                           source=source, user_id=session.get("user_id"))
    except Exception as e:
        # Loi ghi lich su khong duoc lam hong ket qua du doan
        app.logger.warning("Khong ghi duoc lich su: %s", e)


def suggestions(row):
    """Yeu to quan trong ma khach dang cham diem thap -> goi y cai thien."""
    out = []
    for col in TOP_FEATURES:
        if col in SURVEY_COLS:
            v = row.get(col)
            if v is not None and 1 <= v <= 3:
                out.append({"name": vn(col), "score": int(v)})
    return out[:5]


# ----------------------------------------------------------------------
# BIEN DUNG CHUNG CHO MOI TRANG
# ----------------------------------------------------------------------
@app.context_processor
def bien_chung():
    u = auth.nguoi_dung()
    return {"nguoi_dung": u,
            "la_quan_tri": bool(u and u["role"] == "quan_tri"),
            "ten_vai_tro": auth.VAI_TRO,
            "co_mau_test": MAU_TEST is not None}


# ----------------------------------------------------------------------
# DANG KY / DANG NHAP
# ----------------------------------------------------------------------
@app.route("/dang-ky", methods=["GET", "POST"])
def trang_dang_ky():
    la_nguoi_dau = db.dem_users() == 0
    if request.method == "POST":
        u = (request.form.get("username") or "").strip()
        p = request.form.get("password") or ""
        p2 = request.form.get("password2") or ""
        loi = auth.kiem_tra_dang_ky(u, p, p2)
        if not loi:
            uid, role = auth.dang_ky(u, p)
            if uid:
                auth.ghi_session(db.tim_user_id(uid))
                flash("Tạo tài khoản thành công. Vai trò: %s."
                      % auth.VAI_TRO[role], "ok")
                return redirect(url_for("index"))
            loi.append("Không tạo được tài khoản, vui lòng thử lại.")
        for e in loi:
            flash(e, "warn")
        return render_template("dang_ky.html", username=u, la_nguoi_dau=la_nguoi_dau)
    return render_template("dang_ky.html", username="", la_nguoi_dau=la_nguoi_dau)


@app.route("/dang-nhap", methods=["GET", "POST"])
def trang_dang_nhap():
    if request.method == "POST":
        u = (request.form.get("username") or "").strip()
        p = request.form.get("password") or ""
        user = auth.dang_nhap(u, p)
        if user:
            auth.ghi_session(user)
            return redirect(auth.duong_dan_an_toan(
                request.form.get("next") or request.args.get("next"),
                url_for("index")))
        flash("Tên đăng nhập hoặc mật khẩu không đúng.", "warn")
        return render_template("dang_nhap.html", username=u,
                               next=request.args.get("next", ""))
    if db.dem_users() == 0:
        return redirect(url_for("trang_dang_ky"))
    return render_template("dang_nhap.html", username="",
                           next=request.args.get("next", ""))


@app.post("/dang-xuat")
def trang_dang_xuat():
    auth.thoat()
    flash("Đã đăng xuất.", "ok")
    return redirect(url_for("trang_dang_nhap"))


@app.route("/doi-mat-khau", methods=["GET", "POST"])
@auth.can_dang_nhap
def trang_doi_mat_khau():
    """Moi nguoi dung tu doi mat khau cua minh."""
    if request.method == "POST":
        u = auth.nguoi_dung()
        cu = request.form.get("password_cu") or ""
        moi = request.form.get("password") or ""
        moi2 = request.form.get("password2") or ""
        loi = auth.kiem_tra_doi_mat_khau(u, cu, moi, moi2)
        if not loi:
            auth.doi_mat_khau(u["id"], moi)
            flash("Đã đổi mật khẩu.", "ok")
            return redirect(url_for("index"))
        for e in loi:
            flash(e, "warn")
    return render_template("doi_mat_khau.html")


@app.get("/tai-khoan")
@auth.can_quan_tri
def trang_tai_khoan():
    return render_template("tai_khoan.html", users=db.danh_sach_users(),
                           toi=session.get("user_id"))


@app.post("/tai-khoan/<int:uid>/vai-tro")
@auth.can_quan_tri
def doi_vai_tro(uid):
    """Quan tri doi vai tro cua tai khoan khac."""
    role = request.form.get("role")
    u = db.tim_user_id(uid)
    if u is None or role not in auth.VAI_TRO:
        flash("Yêu cầu không hợp lệ.", "warn")
    elif uid == session.get("user_id"):
        flash("Không tự đổi vai trò của chính mình.", "warn")
    else:
        db.doi_vai_tro(uid, role)
        flash("Đã đổi vai trò của %s thành %s."
              % (u["username"], auth.VAI_TRO[role]), "ok")
    return redirect(url_for("trang_tai_khoan"))


@app.post("/tai-khoan/<int:uid>/xoa")
@auth.can_quan_tri
def xoa_tai_khoan(uid):
    u = db.tim_user_id(uid)
    if u is None:
        flash("Tài khoản không tồn tại.", "warn")
    elif uid == session.get("user_id"):
        flash("Không tự xóa tài khoản đang đăng nhập.", "warn")
    else:
        db.xoa_user(uid)
        flash("Đã xóa tài khoản %s. Lịch sử dự đoán của tài khoản này vẫn được giữ."
              % u["username"], "ok")
    return redirect(url_for("trang_tai_khoan"))


# ----------------------------------------------------------------------
# ROUTES
# ----------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
@auth.can_dang_nhap
def index():
    ctx = {
        "fields": FIELDS,
        "metrics": METRICS,
        "model_name": META["model"],
        "threshold": THRESHOLD,
        "values": {},
        "errors": [],
        "result": None,
    }

    if request.method == "POST":
        row, errors = parse_input(request.form)
        ctx["values"] = {k: (request.form.get(k) or "") for k in FEATURES}
        ctx["errors"] = errors
        if not errors:
            proba, label = predict(row)
            ghi_lich_su(row, proba, label, "web")
            ctx["result"] = tao_ket_qua(row, proba, label)
    return render_template("index.html", **ctx)


@app.post("/thu-mau-test")
@auth.can_dang_nhap
def thu_mau_test():
    """Muc kiem tra 1: lay ngau nhien 1 dong co san trong test.csv, du doan
    va so voi nhan that cua dong do."""
    if MAU_TEST is None:
        flash("Chưa có tệp data/raw/test.csv.", "warn")
        return redirect(url_for("index"))
    i = int(np.random.randint(len(MAU_TEST)))
    r = MAU_TEST.iloc[i]
    # di qua dung ham kiem tra nhu khi nguoi dung nhap tay
    src = {c: ("" if pd.isna(r[c]) else str(r[c])) for c in FEATURES}
    row, errors = parse_input(src)
    proba, label = predict(row)
    ghi_lich_su(row, proba, label, "test")
    that = str(r[TARGET])
    ket_qua = tao_ket_qua(row, proba, label)
    ket_qua["mau_test"] = {
        "so_dong": i + 1,           # thu tu dong du lieu trong test.csv
        "nhan_that": that,
        "dung": that == label,
    }
    values = {c: src[c].removesuffix(".0") if c in SURVEY_COLS else src[c]
              for c in FEATURES}
    return render_template("index.html", fields=FIELDS, metrics=METRICS,
                           model_name=META["model"], threshold=THRESHOLD,
                           values=values, errors=errors, result=ket_qua,
                           )


@app.post("/api/predict")
def api_predict():
    """API cho he thong khac goi. Gui JSON gom cac cot trong feature_order."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Body phai la JSON dang object."}), 400

    row, errors = parse_input(data)
    if errors:
        return jsonify({"error": "Du lieu khong hop le", "details": errors}), 400

    proba, label = predict(row)
    ghi_lich_su(row, proba, label, "api")
    return jsonify({
        "probability_dissatisfied": round(proba, 6),
        "label": label,
        "threshold": THRESHOLD,
    })


@app.get("/lich-su")
@auth.can_dang_nhap
def lich_su():
    """Lich su du doan. Nhan vien chi thay cua minh, quan tri thay tat ca."""
    u = auth.nguoi_dung()
    chi_cua_minh = None if u["role"] == "quan_tri" else u["id"]
    page = request.args.get("page", 1, type=int)
    loc_nhan = request.args.get("nhan") or None
    rows, total = db.get_predictions(page=page, label=loc_nhan,
                                     user_id=chi_cua_minh)
    so_trang = max(1, -(-total // db.PAGE_SIZE))
    return render_template(
        "lich_su.html",
        rows=rows, total=total, page=page, so_trang=so_trang,
        loc_nhan=loc_nhan, positive=POSITIVE, negative=NEGATIVE,
        vals=VALUE_LABELS, tom_tat=db.summary(chi_cua_minh),
    )


# ----------------------------------------------------------------------
# DU DOAN HANG LOAT TU CSV
# ----------------------------------------------------------------------
def doc_csv(storage):
    """Doc file CSV nguoi dung tai len. Tra ve (DataFrame, danh_sach_loi)."""
    ten = (storage.filename or "").lower()
    if not ten.endswith(".csv"):
        return None, ["Chỉ nhận tệp có đuôi .csv."]
    raw = storage.read()
    if not raw:
        return None, ["Tệp rỗng."]
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc)
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            return None, ["Không đọc được tệp CSV: %s" % e]
    else:
        return None, ["Không nhận dạng được bảng mã của tệp."]

    if len(df) == 0:
        return None, ["Tệp không có dòng dữ liệu nào."]
    if len(df) > MAX_DONG_CSV:
        return None, ["Tệp có %d dòng, vượt giới hạn %d dòng mỗi lần."
                      % (len(df), MAX_DONG_CSV)]

    df = df.drop(columns=[c for c in META["dropped_columns"] if c in df.columns],
                 errors="ignore")
    thieu = [c for c in FEATURES if c not in df.columns]
    if thieu:
        return None, ["Tệp thiếu %d cột bắt buộc: %s"
                      % (len(thieu), ", ".join(thieu[:8])
                         + (" …" if len(thieu) > 8 else ""))]
    return df, []


def chong_cong_thuc(v):
    """Chan Excel hieu nham o bat dau bang = + - @ la cong thuc."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
        return "'" + v
    return v


@app.route("/hang-loat", methods=["GET", "POST"])
@auth.can_dang_nhap
def hang_loat():
    ctx = {"ket_qua": None, "errors": [], "max_dong": MAX_DONG_CSV,
           "features": FEATURES}
    if request.method == "POST":
        f = request.files.get("file")
        if f is None or not f.filename:
            ctx["errors"] = ["Chưa chọn tệp nào."]
            return render_template("hang_loat.html", **ctx)

        df, loi = doc_csv(f)
        if loi:
            ctx["errors"] = loi
            return render_template("hang_loat.html", **ctx)

        proba, label = predict_nhieu(df)
        out = df.copy()
        out["xac_suat_khong_hai_long"] = proba.round(6)
        out["du_doan"] = label

        # Luu ket qua RIENG cho tung nguoi dung, khong dung bien toan cuc
        # (neu dung chung, hai nguoi se tai nham file cua nhau).
        buf = io.StringIO()
        out.map(chong_cong_thuc).to_csv(buf, index=False)
        KET_QUA_CSV[session.get("user_id")] = buf.getvalue()

        n_neg = int((label == POSITIVE).sum())
        danh_gia = None
        if TARGET in df.columns:
            # Tep co san nhan that (vd lay tu test.csv) -> cham diem luon
            that = df[TARGET].astype(str).to_numpy()
            hop_le = np.isin(that, [POSITIVE, NEGATIVE])
            if hop_le.any():
                t, d = that[hop_le] == POSITIVE, label[hop_le] == POSITIVE
                tp = int((t & d).sum())
                danh_gia = {
                    "so_dong": int(hop_le.sum()),
                    "accuracy": round(100 * float((t == d).mean()), 2),
                    "recall": round(100 * tp / max(1, int(t.sum())), 2),
                    "precision": round(100 * tp / max(1, int(d.sum())), 2),
                }
        ctx["ket_qua"] = {
            "danh_gia": danh_gia,
            "so_dong": len(out),
            "so_khong_hai_long": n_neg,
            "ty_le": round(100 * n_neg / len(out), 1),
            "proba_tb": round(float(proba.mean()) * 100, 1),
            "xem_truoc": out.head(10).to_dict("records"),
            "cot_xem": ["Class", "Type of Travel", "Age",
                        "xac_suat_khong_hai_long", "du_doan"],
        }
        # ghi lich su mot ban ghi tong hop
        try:
            db.save_prediction(
                inputs={"_hang_loat": True, "so_dong": len(out),
                        "ten_tep": f.filename},
                proba=float(proba.mean()), label="hàng loạt",
                threshold=THRESHOLD, model_name=META["model"],
                source="csv", user_id=session.get("user_id"))
        except Exception as e:
            app.logger.warning("Khong ghi duoc lich su hang loat: %s", e)

    return render_template("hang_loat.html", **ctx)


@app.get("/hang-loat/tep-mau")
@auth.can_dang_nhap
def tai_tep_mau():
    """Tep CSV mau rong (chi co dong tieu de) de nhap du lieu thu thap duoc."""
    return Response(
        (",".join(FEATURES) + "\n").encode("utf-8-sig"),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=tep_mau.csv"})


@app.get("/hang-loat/tai-ve")
@auth.can_dang_nhap
def tai_ket_qua():
    data = KET_QUA_CSV.get(session.get("user_id"))
    if not data:
        flash("Chưa có kết quả nào để tải. Hãy tải tệp lên trước.", "warn")
        return redirect(url_for("hang_loat"))
    return Response(
        data.encode("utf-8-sig"),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=ket_qua_du_doan.csv"})


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": META["model"],
                    "sklearn": META["sklearn_version"]})


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Du lieu gui len qua lon."}), 413


@app.errorhandler(500)
def server_error(e):
    # Khong tra stack trace ra ngoai
    return jsonify({"error": "Loi phia may chu."}), 500


if __name__ == "__main__":
    # debug=True chi dung khi dang code. TAT truoc khi demo/nop bai.
    app.run(host="127.0.0.1", port=5000, debug=False)
