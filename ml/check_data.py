# -*- coding: utf-8 -*-
"""
check_data.py - Kiem tra dataset truoc khi train (train.csv + test.csv)

Cach dung:
    1. Dat file nay CUNG THU MUC voi train.csv va test.csv
    2. Chay:  python check_data.py
    3. Neu doan sai cot nhan, sua bien TARGET ben duoi

Script chi DOC du lieu, khong ghi/sua gi ca.
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# CAU HINH
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TARGET = None          # None = tu doan. Hoac gan cung: TARGET = "satisfaction"
LEAK_AUC = 0.90        # AUC 1 feature vuot nguong nay -> nghi leakage
HIGH_MISS = 0.40       # thieu hon 40% -> canh bao
PSI_WARN = 0.20        # PSI vuot nguong nay -> lech phan phoi train/test

CANDIDATE_TARGETS = [
    "satisfaction", "satisfied", "satisfaction_v2", "churn", "exited",
    "target", "label", "class", "y", "outcome", "result",
]

warns = []


def W(msg):
    warns.append(msg)
    print("  [!] " + msg)


def head(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


# ----------------------------------------------------------------------
# 1. NAP DU LIEU
# ----------------------------------------------------------------------
head("1. NAP DU LIEU")

def load(name):
    p = DATA_DIR / name
    if not p.exists():
        print("KHONG TIM THAY: %s" % p)
        print("File .csv co trong thu muc nay:",
              [f.name for f in DATA_DIR.glob("*.csv")])
        sys.exit(1)
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="latin-1", on_bad_lines="skip")


train = load(TRAIN_FILE)
test = load(TEST_FILE)

print("train : %d dong x %d cot" % train.shape)
print("test  : %d dong x %d cot" % test.shape)
print("ti le test/(train+test) = %.1f%%"
      % (100 * len(test) / (len(train) + len(test))))

only_train = [c for c in train.columns if c not in test.columns]
only_test = [c for c in test.columns if c not in train.columns]
if only_train:
    print("\nCot chi co trong TRAIN:", only_train)
if only_test:
    W("Cot chi co trong TEST (test co cot ma train khong co): %s" % only_test)

# thu tu cot
common = [c for c in train.columns if c in test.columns]
if [c for c in train.columns if c in common] != [c for c in test.columns if c in common]:
    W("Thu tu cot cua train va test KHAC nhau -> phai chon cot theo TEN, "
      "khong bao gio theo vi tri (iloc) khi predict.")


# ----------------------------------------------------------------------
# 2. XAC DINH COT NHAN
# ----------------------------------------------------------------------
head("2. COT NHAN (TARGET)")

if TARGET is None:
    low = {c.lower().strip(): c for c in train.columns}
    for cand in CANDIDATE_TARGETS:
        if cand in low:
            TARGET = low[cand]
            break

if TARGET is None:
    # doan: cot cuoi cung co it gia tri duy nhat
    tail = [c for c in train.columns if 2 <= train[c].nunique() <= 10]
    if tail:
        TARGET = tail[-1]

if TARGET is None or TARGET not in train.columns:
    print("Khong tu doan duoc cot nhan.")
    print("Danh sach cot:", list(train.columns))
    print("-> Mo file nay, sua dong  TARGET = None  thanh ten cot nhan, roi chay lai.")
    sys.exit(1)

print("Dung cot nhan: '%s'  (sua bien TARGET neu sai)" % TARGET)
print("\nPhan bo nhan trong TRAIN:")
tr_dist = train[TARGET].value_counts(normalize=True).sort_index()
print((tr_dist * 100).round(2).to_string())

maj = tr_dist.max()
print("\nLop lon nhat chiem %.1f%% -> doan het theo lop nay da dat accuracy %.1f%%."
      % (maj * 100, maj * 100))
if maj > 0.65:
    W("Nhan mat can bang (lop lon nhat %.1f%%). KHONG danh gia bang accuracy. "
      "Dung precision/recall/F1 cua lop thieu so + confusion matrix + PR-AUC."
      % (maj * 100))

if TARGET in test.columns:
    te_dist = test[TARGET].value_counts(normalize=True).sort_index()
    print("\nPhan bo nhan trong TEST:")
    print((te_dist * 100).round(2).to_string())
    gap = (tr_dist - te_dist).abs().max()
    if pd.notna(gap) and gap > 0.05:
        W("Phan bo nhan train/test lech %.1f diem %% -> test khong dai dien cho train."
          % (gap * 100))
else:
    W("TEST khong co cot nhan '%s' -> khong the tu danh gia tren test. "
      "Phai tach validation tu train." % TARGET)


# ----------------------------------------------------------------------
# 3. THIEU DU LIEU / TRUNG LAP
# ----------------------------------------------------------------------
head("3. THIEU DU LIEU VA TRUNG LAP")

miss = train.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]
if len(miss) == 0:
    print("Train: khong co gia tri thieu.")
else:
    print("Train - ti le thieu (%):")
    print((miss * 100).round(2).to_string())
    for c, r in miss.items():
        if r > HIGH_MISS:
            W("Cot '%s' thieu %.1f%% -> can nhac bo hoac tao co 'is_missing'."
              % (c, r * 100))

# cot thieu o test nhung day o train -> web se sap khi gap NaN
mt = test.isna().mean()
for c in common:
    if mt.get(c, 0) > 0 and train[c].isna().mean() == 0:
        W("Cot '%s' day du o train nhung thieu %.1f%% o test -> pipeline phai co "
          "buoc imputer, neu khong web se loi khi gap o trong."
          % (c, mt[c] * 100))

dup = train.duplicated().sum()
print("\nTrain - so dong trung lap hoan toan: %d" % dup)
if dup > 0:
    W("Co %d dong trung lap trong train (%.2f%%) -> nen bo bang drop_duplicates(), "
      "neu khong mo hinh se hoc lech." % (dup, 100 * dup / len(train)))

# ro ri giua train va test: dong xuat hien o CA HAI
try:
    feat_cols = [c for c in common if c != TARGET]
    key_tr = train[feat_cols].astype(str).agg("|".join, axis=1)
    key_te = test[feat_cols].astype(str).agg("|".join, axis=1)
    overlap = len(set(key_tr) & set(key_te))
    print("So dong (theo feature) xuat hien o CA train va test: %d" % overlap)
    if overlap > 0.01 * len(test):
        W("%d dong trung giua train va test -> diem tren test bi thoi phong. "
          "Phai bo trung truoc khi danh gia." % overlap)
except Exception:
    pass


# ----------------------------------------------------------------------
# 4. COT VO DUNG / ID
# ----------------------------------------------------------------------
head("4. COT NEN BO")

drop_sug = []
for c in train.columns:
    if c == TARGET:
        continue
    n = train[c].nunique(dropna=True)
    if n <= 1:
        W("'%s' chi co 1 gia tri (hang so) -> bo." % c)
        drop_sug.append(c)
    elif n > 0.95 * len(train):
        W("'%s' co %d gia tri khac nhau tren %d dong -> giong ID, bo (neu giu, "
          "mo hinh se hoc thuoc long)." % (c, n, len(train)))
        drop_sug.append(c)
    elif c.lower() in ("id", "index", "unnamed: 0", "customerid", "customer_id"):
        W("'%s' la cot dinh danh -> bo." % c)
        drop_sug.append(c)

if not drop_sug:
    print("Khong phat hien cot hang so / ID.")
else:
    print("\nGoi y: df = df.drop(columns=%s)" % drop_sug)


# ----------------------------------------------------------------------
# 5. KIEU DU LIEU VA SO MUC
# ----------------------------------------------------------------------
head("5. KIEU DU LIEU")

num = train.select_dtypes(include=[np.number]).columns.tolist()
cat = train.select_dtypes(exclude=[np.number]).columns.tolist()
num = [c for c in num if c != TARGET]
cat = [c for c in cat if c != TARGET]

print("So (%d): %s" % (len(num), num))
print("\nChu / hang muc (%d):" % len(cat))
for c in cat:
    vals = train[c].dropna().unique()[:6]
    print("  %-28s %3d muc   vd: %s" % (c, train[c].nunique(), list(vals)))
    if train[c].nunique() > 50:
        W("'%s' co %d muc -> one-hot se no chieu, dung target/ordinal encoding."
          % (c, train[c].nunique()))

# muc co o test ma train khong co -> encoder sap
for c in cat:
    if c in test.columns:
        unseen = set(test[c].dropna().unique()) - set(train[c].dropna().unique())
        if unseen:
            W("'%s': test co %d muc chua tung xuat hien trong train %s -> "
              "OneHotEncoder PHAI dat handle_unknown='ignore'."
              % (c, len(unseen), list(unseen)[:5]))

if num:
    print("\nThong ke cot so:")
    print(train[num].describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())
    for c in num:
        s = train[c].dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            out = ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean()
            if out > 0.02:
                W("'%s' co %.1f%% gia tri ngoai vi manh -> kiem tra loi nhap lieu "
                  "hoac dung scaler chiu duoc outlier." % (c, out * 100))
        if (s < 0).any() and any(k in c.lower() for k in
                                 ("age", "tuoi", "delay", "distance", "price",
                                  "amount", "count", "time")):
            W("'%s' co gia tri AM (min=%.2f) - hop ly khong?" % (c, s.min()))


# ----------------------------------------------------------------------
# 6. LEAKAGE
# ----------------------------------------------------------------------
head("6. KIEM TRA RO RI DU LIEU (LEAKAGE) - QUAN TRONG NHAT")

def is_num(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


y = train[TARGET]
if is_num(y):
    y_enc = y.values
else:
    y_enc = pd.factorize(y)[0]

if len(np.unique(y_enc[~pd.isna(y_enc)])) == 2:
    from sklearn.metrics import roc_auc_score

    rows = []
    for c in train.columns:
        if c == TARGET:
            continue
        s = train[c]
        if not is_num(s):
            s = pd.Series(pd.factorize(s)[0])
        s = pd.to_numeric(pd.Series(np.asarray(s)), errors="coerce").fillna(-9999)
        try:
            a = roc_auc_score(y_enc, s)
            rows.append((c, max(a, 1 - a)))
        except Exception:
            continue
    rows.sort(key=lambda t: -t[1])
    print("AUC cua tung feature don le (1.0 = doan dung hoan toan):\n")
    for c, a in rows[:15]:
        flag = "  <== NGHI LEAKAGE" if a >= LEAK_AUC else ""
        print("  %-30s %.3f%s" % (c, a, flag))
    for c, a in rows:
        if a >= LEAK_AUC:
            W("'%s' mot minh dat AUC %.3f. Tu hoi: luc khach hang MOI vao, "
              "minh da co gia tri nay chua? Neu CHUA -> bo cot nay." % (c, a))
    if not any(a >= LEAK_AUC for _, a in rows):
        print("\nKhong co feature nao vuot nguong %.2f -> chua thay dau hieu leakage ro rang."
              % LEAK_AUC)
else:
    print("Nhan khong phai 2 lop -> bo qua kiem tra AUC. Hay tu ra soat bang tay: "
          "co cot nao chi ton tai SAU KHI biet ket qua khong?")

date_like = [c for c in train.columns
             if any(k in c.lower() for k in ("date", "time", "ngay", "thoi_gian", "year", "month"))]
if date_like:
    W("Co cot thoi gian %s -> chia train/test THEO THOI GIAN (qua khu train, "
      "tuong lai test), khong dung train_test_split random." % date_like)


# ----------------------------------------------------------------------
# 7. LECH PHAN PHOI TRAIN vs TEST (PSI)
# ----------------------------------------------------------------------
head("7. LECH PHAN PHOI TRAIN vs TEST")

def psi(a, b, bins=10):
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    if len(a) == 0 or len(b) == 0:
        return np.nan
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pb = np.histogram(b, bins=edges)[0] / len(b)
    pa = np.clip(pa, 1e-6, None)
    pb = np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))

res = []
for c in num:
    if c in test.columns:
        res.append((c, psi(train[c], test[c])))
for c in cat:
    if c in test.columns:
        pa = train[c].value_counts(normalize=True)
        pb = test[c].value_counts(normalize=True)
        idx = pa.index.union(pb.index)
        pa = pa.reindex(idx).fillna(1e-6)
        pb = pb.reindex(idx).fillna(1e-6)
        res.append((c, float(np.sum((pb - pa) * np.log(pb / pa)))))

res = [(c, v) for c, v in res if pd.notna(v)]
res.sort(key=lambda t: -t[1])
print("PSI (<0.1 giong nhau | 0.1-0.25 lech nhe | >0.25 lech manh):\n")
for c, v in res[:12]:
    flag = "  <== LECH" if v > PSI_WARN else ""
    print("  %-30s %.3f%s" % (c, v, flag))
for c, v in res:
    if v > PSI_WARN:
        W("'%s' lech phan phoi giua train va test (PSI %.2f)." % (c, v))
if not any(v > PSI_WARN for _, v in res):
    print("\nTrain va test co phan phoi tuong dong -> tot.")


# ----------------------------------------------------------------------
# 8. TONG KET
# ----------------------------------------------------------------------
head("8. TONG KET")

if not warns:
    print("Khong phat hien van de dang ke. Dataset san sang de train.")
else:
    print("Co %d canh bao, xu ly theo thu tu nay:\n" % len(warns))
    for i, w in enumerate(warns, 1):
        print("%2d. %s" % (i, w))

print("""
BUOC TIEP THEO
  1. Bo cac cot ID / hang so / nghi leakage.
  2. Goi TAT CA tien xu ly + mo hinh vao MOT sklearn Pipeline, luu bang
     joblib.dump(pipeline, "model.joblib"). Web chi load dung file nay.
  3. Danh gia bang classification_report + confusion_matrix, doc ky
     recall cua lop "khong hai long", khong nhin accuracy.
  4. Doi chieu: lay 5 dong tu test.csv, predict trong notebook va tren web
     -> ket qua phai khop tuyet doi.
""")