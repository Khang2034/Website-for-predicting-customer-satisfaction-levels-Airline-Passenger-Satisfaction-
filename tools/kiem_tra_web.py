# -*- coding: utf-8 -*-
"""
kiem_tra_web.py - Doi chieu ket qua WEB voi ket qua SCRIPT TRAIN

Day la buoc nghiem thu quan trong nhat: neu tien xu ly tren web khac voi
luc train, xac suat se lech - va day la cach duy nhat phat hien ra.

Cach dung:
    1. Mo mot cua so PowerShell, chay:  python server.py
    2. Mo cua so THU HAI, chay:         python kiem_tra_web.py

Can co sanity_check.csv (do train_model.py tao ra).
"""

from pathlib import Path
import json
import sys
import urllib.request
import urllib.error

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:5000/api/predict"
TOL = 1e-6          # sai so cho phep

chk_path = ROOT / "outputs" / "logs" / "sanity_check.csv"
meta_path = ROOT / "models" / "model_meta.json"
if not chk_path.exists() or not meta_path.exists():
    sys.exit("Thieu sanity_check.csv hoac model_meta.json. Chay train_model.py truoc.")

meta = json.loads(meta_path.read_text(encoding="utf-8"))
FEATURES = meta["feature_order"]
df = pd.read_csv(chk_path)

print("Goi %s voi %d dong mau...\n" % (URL, len(df)))

ok = 0
for i, r in df.iterrows():
    payload = {}
    for c in FEATURES:
        v = r[c]
        payload[c] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)

    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            got = json.loads(resp.read())
    except urllib.error.URLError as e:
        sys.exit("Khong goi duoc server: %s\n-> Da chay 'python server.py' chua?" % e)

    if "probability_dissatisfied" not in got:
        print("  dong %d: server tra loi loi -> %s" % (i, got))
        continue

    web = got["probability_dissatisfied"]
    exp = float(r["expected_proba"])
    diff = abs(web - exp)
    status = "KHOP" if diff <= TOL else "LECH"
    if diff <= TOL:
        ok += 1
    print("  dong %d: web=%.6f  script=%.6f  chenh=%.2e  [%s]"
          % (i, web, exp, diff, status))
    if got["label"] != r["expected_label"]:
        print("           nhan khac nhau: web='%s' script='%s'"
              % (got["label"], r["expected_label"]))

print("\n%d/%d dong khop." % (ok, len(df)))
if ok == len(df):
    print("""
DAT. Web va script train cho ket qua giong het nhau.
Nghia la pipeline duoc dung lai dung cach, khong co buoc tien xu ly nao
bi lam lai khac di o phia web.""")
else:
    print("""
CHUA DAT. Web dang cho ket qua khac script train. Kiem tra theo thu tu:
  1. server.py co load DUNG file model.joblib moi nhat khong?
  2. Co doan code nao o web tu scale/encode lai du lieu khong?
     (tat ca tien xu ly phai nam TRONG pipeline, web khong lam gi them)
  3. Thu tu va ten cot khi tao DataFrame co dung 'feature_order' khong?
  4. O trong co bi bien thanh 0 thay vi NaN khong?""")