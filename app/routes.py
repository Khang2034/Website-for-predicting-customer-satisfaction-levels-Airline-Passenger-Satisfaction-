# -*- coding: utf-8 -*-
"""routes.py - Cac route cua web (chuyen tu server.py cu)."""

from flask import Blueprint, render_template, request, jsonify

from .predictor import (
    FIELDS, METRICS, META, THRESHOLD, FEATURES, POSITIVE,
    parse_input, predict, suggestions,
)

bp = Blueprint("main", __name__)


@bp.route("/", methods=["GET", "POST"])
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


@bp.post("/api/predict")
def api_predict():
    """API cho he thong khac goi. Gui JSON gom cac cot trong feature_order."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Body phai la JSON dang object."}), 400

    row, errors = parse_input(data)
    if errors:
        return jsonify({"error": "Du lieu khong hop le", "details": errors}), 400

    proba, label = predict(row)
    return jsonify({
        "probability_dissatisfied": round(proba, 6),
        "label": label,
        "threshold": THRESHOLD,
    })


@bp.get("/health")
def health():
    return jsonify({"status": "ok", "model": META["model"],
                    "sklearn": META["sklearn_version"]})


@bp.app_errorhandler(413)
def too_large(e):
    return jsonify({"error": "Du lieu gui len qua lon."}), 413


@bp.app_errorhandler(500)
def server_error(e):
    # Khong tra stack trace ra ngoai
    return jsonify({"error": "Loi phia may chu."}), 500
