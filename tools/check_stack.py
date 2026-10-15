# -*- coding: utf-8 -*-
"""
check_stack.py - Xac dinh stack va kiem tra cach web nap model

Cach dung:
    1. Dat file nay o THU MUC GOC cua project (cho co server.py)
    2. Chay:  python check_stack.py

Script chi DOC, khong sua gi ca.
"""

from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", "env", "node_modules",
             ".idea", ".vscode", ".pytest_cache", "site-packages", "dist", "build"}

notes = []


def N(msg):
    notes.append(msg)
    print("  [!] " + msg)


def head(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


def pyfiles():
    for p in BASE.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name == Path(__file__).name:
            continue
        yield p


def read(p):
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return p.read_text(encoding=enc)
        except (UnicodeDecodeError, OSError):
            continue
    return ""


# ----------------------------------------------------------------------
head("1. PYTHON DANG CHAY")
# ----------------------------------------------------------------------
print("Phien ban  :", sys.version.split()[0])
print("Duong dan  :", sys.executable)
print("Thu muc    :", BASE)
if sys.version_info >= (3, 14):
    N("Python %d.%d con rat moi - mot so thu vien (xgboost, lightgbm, tensorflow) "
      "co the chua co ban dung san cho Windows. Neu 'pip install' loi, "
      "dung Python 3.11 hoac 3.12 cho do an."
      % sys.version_info[:2])


# ----------------------------------------------------------------------
head("2. CAU TRUC PROJECT")
# ----------------------------------------------------------------------
def tree(d, prefix="", depth=0):
    if depth > 2:
        return
    try:
        items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except OSError:
        return
    items = [p for p in items if p.name not in SKIP_DIRS and not p.name.startswith(".")]
    for p in items[:40]:
        if p.is_dir():
            print(prefix + "[" + p.name + "]")
            tree(p, prefix + "    ", depth + 1)
        else:
            size = p.stat().st_size
            unit = "%.1f MB" % (size / 1e6) if size > 1e6 else "%d KB" % (size // 1024)
            print("%s%-38s %s" % (prefix, p.name, unit))


tree(BASE)

markers = {
    "requirements.txt": "danh sach thu vien",
    "pyproject.toml": "cau hinh project",
    "package.json": "co frontend JavaScript rieng",
    "manage.py": "DJANGO",
    "Dockerfile": "dong goi Docker",
    ".env": "bien moi truong - KHONG duoc commit len git",
}
print()
for f, desc in markers.items():
    if (BASE / f).exists():
        print("  co %-22s -> %s" % (f, desc))

for d in ("templates", "static", "src", "notebooks", "models", "data"):
    if (BASE / d).is_dir():
        print("  co thu muc %-16s -> %s" % (d + "/", {
            "templates": "render HTML phia server (Jinja2)",
            "static": "css/js/anh",
            "src": "ma nguon frontend",
            "notebooks": "notebook phan tich",
            "models": "file model",
            "data": "du lieu",
        }[d]))


# ----------------------------------------------------------------------
head("3. FRAMEWORK WEB")
# ----------------------------------------------------------------------
SIGS = [
    ("Flask",     r"from\s+flask\s+import|import\s+flask", r"@\w+\.route"),
    ("FastAPI",   r"from\s+fastapi\s+import|import\s+fastapi", r"@\w+\.(get|post|put)"),
    ("Streamlit", r"import\s+streamlit", r"st\.\w+"),
    ("Django",    r"from\s+django|import\s+django", r"urlpatterns"),
    ("Gradio",    r"import\s+gradio", r"gr\.\w+"),
]

found = {}
for p in pyfiles():
    txt = read(p)
    for name, imp, use in SIGS:
        if re.search(imp, txt):
            found.setdefault(name, []).append((p, bool(re.search(use, txt))))

if not found:
    N("Khong tim thay framework web nao trong cac file .py. "
      "Hoac bạn chua viet phan web, hoac file web nam ngoai thu muc nay.")
else:
    for name, hits in found.items():
        main = [p for p, used in hits if used] or [p for p, _ in hits]
        rel = main[0].relative_to(BASE)
        print("%-12s -> file chinh: %s" % (name, rel))
        cmd = {
            "Flask": "python %s" % rel,
            "FastAPI": "uvicorn %s:app --reload" % str(rel).replace(".py", "").replace("\\", "."),
            "Streamlit": "streamlit run %s" % rel,
            "Django": "python manage.py runserver",
            "Gradio": "python %s" % rel,
        }[name]
        print("%-12s    lenh chay: %s" % ("", cmd))
    if len(found) > 1:
        N("Phat hien %d framework: %s. Chon MOT de lam san pham chinh, "
          "de lan lon se kho trinh bay." % (len(found), ", ".join(found)))


# ----------------------------------------------------------------------
head("4. THU VIEN DA CAI")
# ----------------------------------------------------------------------
try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:
    version = None

WANT = ["flask", "fastapi", "uvicorn", "streamlit", "django", "gradio",
        "pandas", "numpy", "scikit-learn", "joblib", "xgboost", "lightgbm",
        "catboost", "matplotlib", "seaborn", "imbalanced-learn", "shap"]

missing = []
for pkg in WANT:
    try:
        print("  %-20s %s" % (pkg, version(pkg)))
    except Exception:
        missing.append(pkg)
print("\n  chua cai:", ", ".join(missing) if missing else "(khong)")

req = BASE / "requirements.txt"
if req.exists():
    listed = {re.split(r"[=<>\[ ]", l.strip())[0].lower()
              for l in read(req).splitlines() if l.strip() and not l.startswith("#")}
    used = {k.lower() for k in found}
    for f in used:
        if f not in listed:
            N("'%s' dang duoc dung nhung KHONG co trong requirements.txt." % f)
else:
    N("Chua co requirements.txt. Tao bang: pip freeze > requirements.txt "
      "(nop do an nen co file nay).")


# ----------------------------------------------------------------------
head("5. MODEL: FILE VA CACH NAP  <-- quan trong nhat")
# ----------------------------------------------------------------------
model_files = [p for p in BASE.rglob("*")
               if p.suffix.lower() in (".joblib", ".pkl", ".sav", ".h5", ".keras", ".json")
               and not any(x in SKIP_DIRS for x in p.parts)
               and p.name not in ("package.json", "package-lock.json")]

if not model_files:
    N("Khong tim thay file model da luu (.joblib/.pkl). Web dang train lai moi lan "
      "chay? Neu vay phai tach: train mot lan -> luu file -> web chi load.")
else:
    print("File model tim duoc:")
    for p in model_files:
        print("  %-45s %.1f KB" % (p.relative_to(BASE), p.stat().st_size / 1024))

LOAD_RE = re.compile(r"(joblib\.load|pickle\.load|load_model|pd\.read_pickle)")
hits = []
for p in pyfiles():
    for i, line in enumerate(read(p).splitlines(), 1):
        if LOAD_RE.search(line):
            indent = len(line) - len(line.lstrip())
            hits.append((p, i, indent, line.strip()))

if not hits:
    N("Khong thay dong code nao load model. Web chua noi voi model?")
else:
    print("\nNoi load model:")
    for p, i, indent, line in hits:
        where = "cap module (dung)" if indent == 0 else "trong ham (indent=%d)" % indent
        print("  %s:%d  [%s]\n      %s" % (p.relative_to(BASE), i, where, line[:80]))
        if indent > 0:
            N("%s dong %d: model duoc load BEN TRONG ham -> moi request load lai "
              "tu dia, web se rat cham. Chuyen len dau file, ngoai moi ham."
              % (p.name, i))

# pipeline hay model tran
for p in pyfiles():
    txt = read(p)
    if LOAD_RE.search(txt):
        has_pipe = re.search(r"Pipeline|ColumnTransformer", txt)
        manual = re.search(r"(StandardScaler|LabelEncoder|OneHotEncoder|get_dummies|"
                           r"\.map\(|replace\()", txt)
        if manual and not has_pipe:
            N("%s: dang tien xu ly BANG TAY o web (scaler/encoder/map) ma khong dung "
              "Pipeline. Day la nguyen nhan pho bien nhat khien ket qua tren web "
              "LECH so voi notebook. Hay goi ca tien xu ly + model vao mot Pipeline "
              "roi joblib.dump mot lan." % p.name)


# ----------------------------------------------------------------------
head("6. RUI RO KHAC")
# ----------------------------------------------------------------------
for p in pyfiles():
    txt = read(p)
    if re.search(r"debug\s*=\s*True", txt):
        N("%s: dang bat debug=True. Tat truoc khi demo/nop." % p.name)
    if re.search(r"(password|secret|api_key|token)\s*=\s*[\"'][^\"']{4,}", txt, re.I):
        N("%s: co ve dang ghi mat khau/khoa truc tiep trong code -> chuyen sang .env."
          % p.name)
    if re.search(r"iloc\[.*\]\s*$", txt, re.M) and re.search(r"predict", txt):
        N("%s: co dung iloc gan cho predict - hay chon cot theo TEN, khong theo vi tri."
          % p.name)

if not (BASE / ".gitignore").exists() and (BASE / ".git").exists():
    N("Co git nhung khong co .gitignore -> de vo tinh commit du lieu va venv.")


# ----------------------------------------------------------------------
head("7. TONG KET")
# ----------------------------------------------------------------------
print("Stack:", ", ".join(found) if found else "chua xac dinh")
if not notes:
    print("Khong phat hien van de.")
else:
    print("\n%d diem can xu ly:\n" % len(notes))
    for i, m in enumerate(notes, 1):
        print("%2d. %s" % (i, m))