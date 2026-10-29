# -*- coding: utf-8 -*-
"""
server.py - Web du doan do hai long khach hang (Flask)

Cau truc thu muc:
    do an 2/
        run.py                    <- diem khoi chay: python run.py
        app/server.py             <- tep nay
        app/database.py
        app/templates/, app/static/
        models/model.joblib       <- do ml/train_model.py tao ra
        models/model_meta.json    <- do ml/train_model.py tao ra

Chay:
    python run.py
Roi mo trinh duyet: http://127.0.0.1:5000
"""

from pathlib import Path
import json

import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

from app import database as db

ROOT = Path(__file__).resolve().parents[1]   # goc du an

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024   # chan file/post qua lon

# ----------------------------------------------------------------------
# NAP MODEL MOT LAN DUY NHAT (cap module, khong nam trong ham)
# Neu dat joblib.load ben trong ham view, moi request se doc lai tu o dia.
# ----------------------------------------------------------------------
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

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
    proba = float(MODEL.predict_proba(X)[0][POS_IDX])
    label = POSITIVE if proba >= THRESHOLD else NEGATIVE
    return proba, label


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
# ROUTES
# ----------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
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
            try:
                db.save_prediction(inputs=row, proba=proba, label=label,
                                   threshold=THRESHOLD, model_name=META["model"],
                                   source="web")
            except Exception as e:
                # Loi ghi lich su khong duoc lam hong ket qua du doan
                app.logger.warning("Khong ghi duoc lich su: %s", e)
            ctx["result"] = {
                "proba": proba,
                "percent": round(proba * 100, 1),
                "label": label,
                "is_negative": label == POSITIVE,
                "text": ("Nhiều khả năng KHÔNG hài lòng" if label == POSITIVE
                         else "Nhiều khả năng HÀI LÒNG"),
                "suggestions": suggestions(row),
            }
    return render_template("index.html", **ctx)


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
    try:
        db.save_prediction(inputs=row, proba=proba, label=label,
                           threshold=THRESHOLD, model_name=META["model"],
                           source="api")
    except Exception as e:
        app.logger.warning("Khong ghi duoc lich su: %s", e)
    return jsonify({
        "probability_dissatisfied": round(proba, 6),
        "label": label,
        "threshold": THRESHOLD,
    })


@app.get("/lich-su")
def lich_su():
    """Trang lich su cac lan du doan da thuc hien."""
    page = request.args.get("page", 1, type=int)
    loc_nhan = request.args.get("nhan") or None
    rows, total = db.get_predictions(page=page, label=loc_nhan)
    per = db.PAGE_SIZE
    so_trang = max(1, -(-total // per))
    return render_template(
        "lich_su.html",
        rows=rows, total=total, page=page, so_trang=so_trang,
        loc_nhan=loc_nhan, positive=POSITIVE, negative=NEGATIVE,
        vals=VALUE_LABELS, tom_tat=db.summary(),
    )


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
