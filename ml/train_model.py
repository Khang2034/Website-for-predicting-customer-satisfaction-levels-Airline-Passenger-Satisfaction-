# -*- coding: utf-8 -*-
"""
train_model.py - Train mo hinh du doan do hai long khach hang

Dat file nay cung thu muc voi train.csv va test.csv, roi chay:
    python train_model.py

Ket qua xuat ra:
    model.joblib        pipeline hoan chinh (imputer + encoder + model) -> web chi load file nay
    model_meta.json     danh sach cot input, gia tri cho phep, nguong, diem danh gia
    sanity_check.csv    5 dong mau + ket qua mong doi, dung de doi chieu voi web
    hinh_confusion.png  ma tran nham lan
    hinh_importance.png do quan trong cua tung yeu to
    ket_qua.txt         toan bo log, dan vao bao cao duoc

Thoi gian chay: khoang 2-5 phut.
"""

from pathlib import Path
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# CAU HINH
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "outputs" / "figures"
LOGS_DIR = ROOT / "outputs" / "logs"
for _d in (MODELS_DIR, FIGURES_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TARGET = None              # None = tu doan
POSITIVE = None            # None = tu doan (uu tien lop "khong hai long")
DROP_COLS = ["Unnamed: 0", "id", "index"]
CV = 3                     # so fold
SELECT_SAMPLE = 30000      # chi dung N dong de CHON mo hinh (cho nhanh); fit cuoi dung toan bo
RANDOM_STATE = 42

log_lines = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log_lines.append(s)


def head(t):
    P("\n" + "=" * 70)
    P(t)
    P("=" * 70)


t0 = time.time()

# ----------------------------------------------------------------------
head("1. NAP DU LIEU")
# ----------------------------------------------------------------------
def load(name):
    p = DATA_DIR / name
    if not p.exists():
        P("KHONG TIM THAY %s" % p)
        P("File csv trong thu muc:", [f.name for f in DATA_DIR.glob("*.csv")])
        sys.exit(1)
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="latin-1")


train = load(TRAIN_FILE)
test = load(TEST_FILE)
P("train: %d dong x %d cot" % train.shape)
P("test : %d dong x %d cot" % test.shape)

# --- cot nhan
if TARGET is None:
    low = {c.lower().strip(): c for c in train.columns}
    for cand in ("satisfaction", "satisfaction_v2", "satisfied", "churn", "target", "label"):
        if cand in low:
            TARGET = low[cand]
            break
if TARGET is None or TARGET not in train.columns:
    P("Khong doan duoc cot nhan. Cot co san:", list(train.columns))
    P("-> Sua bien TARGET trong file nay roi chay lai.")
    sys.exit(1)
P("Cot nhan: '%s'" % TARGET)

if TARGET not in test.columns:
    P("test.csv khong co cot nhan -> khong the danh gia. Dung lai.")
    sys.exit(1)

# --- bo cot ID
dropped = [c for c in DROP_COLS if c in train.columns]
for df in (train, test):
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)
P("Da bo cot ID:", dropped if dropped else "(khong co)")

# --- lop duong (lop can phat hien)
classes = sorted(train[TARGET].astype(str).unique())
P("Cac lop:", classes)
if POSITIVE is None:
    cand = [c for c in classes
            if any(k in c.lower() for k in ("dissatis", "neutral", "unhappy", "khong", "no"))]
    if cand:
        POSITIVE = cand[0]
    else:
        POSITIVE = train[TARGET].astype(str).value_counts().idxmin()
P("Lop duong (lop can phat hien dung): '%s'" % POSITIVE)
P("   -> moi chi so precision/recall/F1 ben duoi deu tinh cho lop nay.")

y_tr = (train[TARGET].astype(str) == POSITIVE).astype(int)
y_te = (test[TARGET].astype(str) == POSITIVE).astype(int)
X_tr = train.drop(columns=[TARGET])
X_te = test.drop(columns=[TARGET])

P("\nTi le lop duong: train %.1f%% | test %.1f%%"
  % (100 * y_tr.mean(), 100 * y_te.mean()))
P("=> Doan het la lop duong da dat accuracy %.1f%%. Day la moc PHAI vuot."
  % (100 * max(y_tr.mean(), 1 - y_tr.mean())))


# ----------------------------------------------------------------------
head("2. PHAN LOAI COT")
# ----------------------------------------------------------------------
def is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


num_cols = [c for c in X_tr.columns if is_num(X_tr[c])]
cat_cols = [c for c in X_tr.columns if c not in num_cols]

# cot khao sat: so nguyen, gia tri nam trong 0..5
survey_cols = []
for c in num_cols:
    v = set(X_tr[c].dropna().unique())
    if v and v.issubset({0, 1, 2, 3, 4, 5}) and len(v) >= 4:
        survey_cols.append(c)

P("Cot so       (%2d): %s" % (len(num_cols), num_cols))
P("Cot hang muc (%2d): %s" % (len(cat_cols), cat_cols))
P("Cot khao sat (%2d): %s" % (len(survey_cols), survey_cols))
P("\nTrong cac cot khao sat, 0 co nghia 'khong ap dung' chu khong phai 'te nhat'.")
P("Script se thu ca 2 cach xu ly va chon cach tot hon.")

n_zero = int((X_tr[survey_cols] == 0).sum().sum()) if survey_cols else 0
P("So o mang gia tri 0 trong cac cot khao sat: %d (%.2f%%)"
  % (n_zero, 100 * n_zero / max(1, len(X_tr) * max(1, len(survey_cols)))))


# ----------------------------------------------------------------------
head("3. XAY PIPELINE")
# ----------------------------------------------------------------------
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, accuracy_score)
from sklearn.inspection import permutation_importance
import joblib
import sklearn

P("scikit-learn", sklearn.__version__)


def zero_to_nan(X):
    """Doi 0 -> NaN trong cac cot khao sat (0 = khong ap dung)."""
    X = pd.DataFrame(X).copy()
    cols = [c for c in survey_cols if c in X.columns]
    if cols:
        X[cols] = X[cols].astype("float64").mask(X[cols] == 0)
    return X


def make_pre(zero_nan, scale):
    """Tao buoc tien xu ly. TAT CA nam trong pipeline -> web khong phai lam lai gi."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            # handle_unknown='ignore': test/web co the gap gia tri chua tung thay
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ], remainder="drop")
    steps = []
    if zero_nan and survey_cols:
        steps.append(("zero", FunctionTransformer(zero_to_nan, feature_names_out="one-to-one")))
    steps.append(("pre", ct))
    return steps


# --- mau nho de chon mo hinh cho nhanh
if len(X_tr) > SELECT_SAMPLE:
    idx = (pd.Series(range(len(X_tr)))
           .sample(SELECT_SAMPLE, random_state=RANDOM_STATE).values)
    Xs, ys = X_tr.iloc[idx], y_tr.iloc[idx]
    P("Dung %d dong (lay mau) de chon mo hinh; fit cuoi cung dung toan bo %d dong."
      % (SELECT_SAMPLE, len(X_tr)))
else:
    Xs, ys = X_tr, y_tr

skf = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)


# ----------------------------------------------------------------------
head("4. 0 = N/A: GIU NGUYEN HAY DOI THANH THIEU?")
# ----------------------------------------------------------------------
probe = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
variant_score = {}
for zn in (False, True):
    if zn and not survey_cols:
        continue
    pipe = Pipeline(make_pre(zn, scale=False) + [("m", probe)])
    s = cross_val_score(pipe, Xs, ys, cv=skf, scoring="roc_auc", n_jobs=1)
    variant_score[zn] = s.mean()
    P("  giu nguyen 0 " if not zn else "  doi 0 -> thieu",
      "  ROC-AUC = %.4f (+/- %.4f)" % (s.mean(), s.std()))

ZERO_NAN = max(variant_score, key=variant_score.get) if len(variant_score) > 1 else False
P("\n=> Chon: %s" % ("doi 0 thanh thieu roi impute" if ZERO_NAN else "giu nguyen 0"))
if len(variant_score) > 1 and abs(variant_score[True] - variant_score[False]) < 0.002:
    P("   (chenh lech khong dang ke - ghi trong bao cao la da thu ca hai cach)")


# ----------------------------------------------------------------------
head("5. SO SANH MO HINH")
# ----------------------------------------------------------------------
MODELS = {
    "LogisticRegression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), True),
    "DecisionTree": (DecisionTreeClassifier(
        min_samples_leaf=2, random_state=RANDOM_STATE), False),
    "RandomForest": (RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE), False),
    # Ngoai 3 mo hinh de bai yeu cau (LogisticRegression, DecisionTree, RandomForest),
    # thu them HistGradientBoosting de so sanh/mo rong.
    "HistGradientBoosting": (HistGradientBoostingClassifier(
        random_state=RANDOM_STATE), False),
}

results = {}
for name, (est, need_scale) in MODELS.items():
    pipe = Pipeline(make_pre(ZERO_NAN, scale=need_scale) + [("m", est)])
    t = time.time()
    s = cross_val_score(pipe, Xs, ys, cv=skf, scoring="roc_auc", n_jobs=1)
    results[name] = s.mean()
    P("  %-22s ROC-AUC = %.4f (+/- %.4f)   [%.0fs]"
      % (name, s.mean(), s.std(), time.time() - t))

BEST = max(results, key=results.get)
P("\n=> Mo hinh tot nhat: %s (ROC-AUC %.4f)" % (BEST, results[BEST]))
best_est, best_scale = MODELS[BEST]
best_pipe = Pipeline(make_pre(ZERO_NAN, scale=best_scale) + [("m", best_est)])


# ----------------------------------------------------------------------
head("6. CHON NGUONG QUYET DINH")
# ----------------------------------------------------------------------
P("Nguong mac dinh 0.5 thuong khong toi uu. Do nguong tren du lieu TRAIN")
P("(bang cross-validation, KHONG dung test) de khong lam ro ri test.\n")

oof = cross_val_predict(best_pipe, Xs, ys, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
prec, rec, thr = precision_recall_curve(ys, oof)
f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
BEST_THR = float(thr[int(np.argmax(f1[:-1]))])
P("Nguong toi da hoa F1 = %.3f  (F1 = %.4f)" % (BEST_THR, f1[:-1].max()))
P("So sanh tai nguong 0.5      : F1 = %.4f"
  % f1_score(ys, (oof >= 0.5).astype(int)))
if abs(BEST_THR - 0.5) < 0.03:
    P("=> Gan 0.5, dung 0.5 cho don gian cung duoc.")


# ----------------------------------------------------------------------
head("7. FIT TOAN BO TRAIN, DANH GIA TREN TEST")
# ----------------------------------------------------------------------
t = time.time()
best_pipe.fit(X_tr, y_tr)
P("Fit xong tren %d dong trong %.0fs" % (len(X_tr), time.time() - t))

proba = best_pipe.predict_proba(X_te)[:, 1]

P("\n--- Tai nguong 0.5 ---")
pred05 = (proba >= 0.5).astype(int)
P(classification_report(y_te, pred05, target_names=["khac", POSITIVE], digits=4))

P("--- Tai nguong %.3f (da toi uu) ---" % BEST_THR)
predT = (proba >= BEST_THR).astype(int)
P(classification_report(y_te, predT, target_names=["khac", POSITIVE], digits=4))

cm = confusion_matrix(y_te, predT)
P("Ma tran nham lan (nguong %.3f):" % BEST_THR)
P("                   du doan khac   du doan '%s'" % POSITIVE)
P("  thuc te khac        %8d        %8d" % (cm[0, 0], cm[0, 1]))
P("  thuc te '%s'  %8d        %8d" % (POSITIVE[:8], cm[1, 0], cm[1, 1]))

auc = roc_auc_score(y_te, proba)
ap = average_precision_score(y_te, proba)
acc = accuracy_score(y_te, predT)
baseline = max(y_te.mean(), 1 - y_te.mean())
P("\nROC-AUC        %.4f" % auc)
P("PR-AUC (AP)    %.4f   (moc ngau nhien = %.4f)" % (ap, y_te.mean()))
P("Accuracy       %.4f   (moc doan het 1 lop = %.4f)" % (acc, baseline))
P("Recall lop '%s' = %.4f  <- chi so quan trong nhat"
  % (POSITIVE, recall_score(y_te, predT)))
P("   Bo sot %d / %d khach thuoc lop nay." % (cm[1, 0], cm[1, 0] + cm[1, 1]))

if acc <= baseline + 0.01:
    P("\n[!] Accuracy khong hon moc doan het 1 lop -> mo hinh chua hoc duoc gi.")
if auc > 0.995:
    P("\n[!] ROC-AUC > 0.995 la BAT THUONG cao. Kiem tra lai leakage.")


# ----------------------------------------------------------------------
head("8. YEU TO ANH HUONG MANH NHAT")
# ----------------------------------------------------------------------
ns = min(5000, len(X_te))
sub = X_te.sample(ns, random_state=RANDOM_STATE)
pi = permutation_importance(best_pipe, sub, y_te.loc[sub.index],
                            n_repeats=3, random_state=RANDOM_STATE,
                            scoring="roc_auc", n_jobs=-1)
imp = (pd.Series(pi.importances_mean, index=X_te.columns)
       .sort_values(ascending=False))
P("Muc giam ROC-AUC khi xao tron tung cot (tren %d dong test):\n" % ns)
for c, v in imp.head(15).items():
    P("  %-38s %.4f" % (c, v))
P("\nDoc: cot dau bang la yeu to anh huong manh nhat den su hai long.")
P("Day la phan tra loi cau hoi 'can cai thien dieu gi' trong bao cao.")


# ----------------------------------------------------------------------
head("9. VE HINH")
# ----------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
BLUE = "#2a78d6"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#e8f1fd", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#d8d7d2",
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
})

# --- ma tran nham lan (thang mot mau, nhat -> dam)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
ax.imshow(cmn, cmap=BLUE_RAMP, vmin=0, vmax=1)
labels = ["Khác", POSITIVE if len(POSITIVE) < 18 else POSITIVE[:16] + "..."]
ax.set_xticks([0, 1], labels)
ax.set_yticks([0, 1], labels)
ax.set_xlabel("Dự đoán")
ax.set_ylabel("Thực tế")
ax.set_title("Ma trận nhầm lẫn (ngưỡng %.2f)" % BEST_THR, color=INK, pad=12, loc="left")
for i in range(2):
    for j in range(2):
        ax.text(j, i, "%d\n%.1f%%" % (cm[i, j], 100 * cmn[i, j]),
                ha="center", va="center", fontsize=11,
                color="#ffffff" if cmn[i, j] > 0.5 else INK)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "hinh_confusion.png", dpi=160)
plt.close(fig)

# --- do quan trong (mot chuoi -> mot mau, khong can legend)
keep = imp[imp > 0.0005]
if len(keep) < 8:
    keep = imp.head(8)
top = keep.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.42 * len(top) + 1.4)))
ax.barh(range(len(top)), top.values, color=BLUE, height=0.62)
ax.set_yticks(range(len(top)),
              [c if len(c) <= 30 else c[:28] + ".." for c in top.index])
ax.set_xlabel("Mức giảm ROC-AUC khi xáo trộn cột")
ax.set_title("Yếu tố ảnh hưởng mạnh nhất đến sự hài lòng",
             color=INK, pad=12, loc="left")
ax.xaxis.grid(True, color="#ebeae6", linewidth=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
for i, v in enumerate(top.values):
    ax.text(v + top.values.max() * 0.015, i, "%.3f" % v,
            va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, top.values.max() * 1.16)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "hinh_importance.png", dpi=160)
plt.close(fig)

P("Da luu hinh_confusion.png va hinh_importance.png")


# ----------------------------------------------------------------------
head("10. XUAT FILE CHO WEB")
# ----------------------------------------------------------------------
joblib.dump(best_pipe, MODELS_DIR / "model.joblib")
P("model.joblib  (%.1f MB) - web CHI can load file nay, khong lam lai tien xu ly"
  % ((MODELS_DIR / "model.joblib").stat().st_size / 1e6))

meta = {
    "model": BEST,
    "sklearn_version": sklearn.__version__,
    "target": TARGET,
    "positive_class": POSITIVE,
    "negative_class": [c for c in classes if c != POSITIVE][0] if len(classes) == 2 else None,
    "threshold": round(BEST_THR, 4),
    "zero_as_missing": bool(ZERO_NAN),
    "dropped_columns": dropped,
    "feature_order": list(X_tr.columns),
    "numeric_columns": num_cols,
    "categorical_columns": cat_cols,
    "survey_columns": survey_cols,
    "categorical_choices": {c: sorted(map(str, X_tr[c].dropna().unique()))
                            for c in cat_cols},
    "numeric_ranges": {c: {"min": float(X_tr[c].min()),
                           "max": float(X_tr[c].max()),
                           "median": float(X_tr[c].median())}
                       for c in num_cols},
    "metrics_on_test": {
        "roc_auc": round(float(auc), 4),
        "pr_auc": round(float(ap), 4),
        "accuracy": round(float(acc), 4),
        "precision_positive": round(float(precision_score(y_te, predT)), 4),
        "recall_positive": round(float(recall_score(y_te, predT)), 4),
        "f1_positive": round(float(f1_score(y_te, predT)), 4),
        "baseline_accuracy": round(float(baseline), 4),
        "n_test": int(len(y_te)),
    },
    "top_features": [{"name": c, "importance": round(float(v), 5)}
                     for c, v in imp.head(10).items()],
}
(MODELS_DIR / "model_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
P("model_meta.json - danh sach cot + gia tri cho phep, dung de sinh form tren web")

# --- file doi chieu web vs notebook
chk = X_te.head(5).copy()
chk["expected_proba"] = best_pipe.predict_proba(X_te.head(5))[:, 1].round(6)
chk["expected_label"] = np.where(chk["expected_proba"] >= BEST_THR,
                                 POSITIVE, meta["negative_class"])
chk.to_csv(LOGS_DIR / "sanity_check.csv", index=False, encoding="utf-8-sig")
P("sanity_check.csv - nhap 5 dong nay vao web, ket qua PHAI khop expected_proba")
P("\nGia tri mong doi:")
for i, r in chk.iterrows():
    P("  dong %d: proba=%.6f -> %s" % (i, r["expected_proba"], r["expected_label"]))

(LOGS_DIR / "ket_qua.txt").write_text("\n".join(log_lines), encoding="utf-8")

head("XONG (%.0f giay)" % (time.time() - t0))
P("""File da tao:
  model.joblib        -> web load file nay
  model_meta.json     -> sinh form input tren web
  sanity_check.csv    -> doi chieu web vs script nay
  hinh_confusion.png  -> dua vao bao cao
  hinh_importance.png -> dua vao bao cao
  ket_qua.txt         -> toan bo log

BUOC TIEP THEO: viet server.py (Flask) doc model_meta.json de sinh form,
load model.joblib MOT LAN o cap module, va predict bang DataFrame co dung
cac cot trong 'feature_order'.""")