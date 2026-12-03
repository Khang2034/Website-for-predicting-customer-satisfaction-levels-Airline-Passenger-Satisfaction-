# -*- coding: utf-8 -*-
"""
eda.py - Phan tich kham pha du lieu (Exploratory Data Analysis)

Sinh 7 bieu do + 1 file nhan xet kem so lieu that, dung cho chuong
"Phan tich du lieu" trong bao cao do an.

Cach dung:
    python eda.py

Tim train.csv tu dong o thu muc hien tai, ../data/raw/, data/raw/.
Ket qua ghi vao outputs/figures/ (hoac thu muc hien tai neu khong co).
"""

from pathlib import Path
import sys
import textwrap
import warnings

# PowerShell hay dung cp1252: in chu co dau se loi UnicodeEncodeError.
# Thay ky tu khong in duoc bang "?" thay vi dung chuong trinh.
try:
    sys.stdout.reconfigure(errors="replace")
except AttributeError:
    pass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]   # goc du an (eda.py nam trong ml/)

# ----------------------------------------------------------------------
# BANG MAU  (mot he mau thong nhat cho ca 7 hinh)
# ----------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK     = "#0b0b0b"
INK2    = "#52514e"
INK3    = "#86847d"
GRID    = "#ebeae6"

BLUE    = "#2a78d6"   # nhom hai long
ORANGE  = "#eb6834"   # nhom khong hai long
AQUA    = "#1baf7a"

SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#e8f1fd", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#b03a3a", "#e08b8b", "#f0efec", "#86b6ef", "#184f95"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#d8d7d2",
    "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 10, "axes.titlesize": 12,
})

notes = []


def N(s):
    notes.append(s)


def style(ax, xgrid=False, ygrid=False):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    out = FIGDIR / name
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("  da luu", out.name)


# ----------------------------------------------------------------------
# NAP DU LIEU
# ----------------------------------------------------------------------
def find(fname):
    p = ROOT / "data" / "raw" / fname
    return p if p.exists() else None


src = find("train.csv")
if src is None:
    sys.exit("Khong tim thay data/raw/train.csv.")

FIGDIR = ROOT / "outputs" / "figures"
LOGDIR = ROOT / "outputs" / "logs"
FIGDIR.mkdir(parents=True, exist_ok=True)
LOGDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(src)
df.drop(columns=[c for c in ("Unnamed: 0", "id") if c in df.columns], inplace=True)
print("Doc %s: %d dong x %d cot" % (src.name, *df.shape))
print("Ghi hinh vao:", FIGDIR)

TARGET = "satisfaction"
if TARGET not in df.columns:
    cand = [c for c in df.columns if df[c].nunique() == 2 and df[c].dtype == object]
    TARGET = cand[-1] if cand else sys.exit("Khong tim thay cot nhan.")

NEG = [v for v in df[TARGET].unique() if "satisf" in str(v) and "dis" in str(v).lower()
       or "neutral" in str(v).lower()]
NEG = NEG[0] if NEG else df[TARGET].value_counts().idxmax()
POS = [v for v in df[TARGET].unique() if v != NEG][0]
df["_khong_hl"] = (df[TARGET] == NEG).astype(int)

SURVEY = [c for c in df.columns
          if df[c].dtype != object and set(df[c].dropna().unique()) <= {0, 1, 2, 3, 4, 5}
          and df[c].nunique() >= 4 and c != "_khong_hl"]

VN = {
    "Inflight wifi service": "Wifi trên máy bay",
    "Departure/Arrival time convenient": "Giờ bay thuận tiện",
    "Ease of Online booking": "Đặt vé online",
    "Gate location": "Vị trí cổng ra",
    "Food and drink": "Đồ ăn, thức uống",
    "Online boarding": "Thủ tục lên máy bay online",
    "Seat comfort": "Độ thoải mái của ghế",
    "Inflight entertainment": "Giải trí trên máy bay",
    "On-board service": "Phục vụ trên máy bay",
    "Leg room service": "Khoảng để chân",
    "Baggage handling": "Xử lý hành lý",
    "Checkin service": "Dịch vụ check-in",
    "Inflight service": "Dịch vụ trong chuyến bay",
    "Cleanliness": "Vệ sinh",
    "Class": "Hạng vé", "Customer Type": "Loại khách hàng",
    "Type of Travel": "Mục đích chuyến bay", "Gender": "Giới tính",
    "Business": "Thương gia", "Eco": "Phổ thông", "Eco Plus": "Phổ thông ĐB",
    "Loyal Customer": "Khách quen", "disloyal Customer": "Khách vãng lai",
    "Business travel": "Công tác", "Personal Travel": "Cá nhân",
    "Male": "Nam", "Female": "Nữ",
}
vn = lambda s: VN.get(s, s)

print("\nDang ve...")

# ======================================================================
# H1. Phan bo nhan
# ======================================================================
cnt = df[TARGET].value_counts()
pct = cnt / cnt.sum() * 100
fig, ax = plt.subplots(figsize=(6.4, 3.2))
labs = ["Không hài lòng /\ntrung lập" if v == NEG else "Hài lòng" for v in cnt.index]
cols = [ORANGE if v == NEG else BLUE for v in cnt.index]
b = ax.barh(labs, cnt.values, color=cols, height=0.55)
for r, v, p_ in zip(b, cnt.values, pct.values):
    ax.text(v + cnt.max() * 0.015, r.get_y() + r.get_height() / 2,
            "%s  (%.1f%%)" % (f"{v:,}".replace(",", "."), p_),
            va="center", fontsize=10, color=INK2)
ax.set_xlim(0, cnt.max() * 1.3)
ax.set_xticks([])
ax.set_title("Phân bố nhãn trong tập huấn luyện", loc="left", pad=12)
style(ax)
save(fig, "eda_1_phan_bo_nhan.png")
if pct.max() <= 60:
    _cb = ("Hai lớp khá cân bằng nên không cần kỹ thuật lấy mẫu lại; ngưỡng quyết định "
           "mặc định 0.5 nhiều khả năng đã hợp lý.")
elif pct.max() <= 75:
    _cb = ("Dữ liệu lệch nhẹ về một lớp. Nên theo dõi recall của lớp thiểu số và cân "
           "nhắc dò lại ngưỡng quyết định thay vì giữ 0.5.")
else:
    _cb = ("Dữ liệu mất cân bằng rõ. Tuyệt đối không đánh giá bằng accuracy; phải dùng "
           "recall, F1 của lớp thiểu số và PR-AUC, đồng thời dò lại ngưỡng.")
N("Phân bố nhãn: %.1f%% không hài lòng và %.1f%% hài lòng. Mốc đoán theo lớp đa số "
  "là %.1f%% — mọi mô hình phải vượt mốc này mới có giá trị. %s"
  % (pct.get(NEG, 0), pct.get(POS, 0), pct.max(), _cb))

# ======================================================================
# H2. Ty le khong hai long theo 3 nhom (small multiples)
# ======================================================================
groups = [c for c in ("Class", "Type of Travel", "Customer Type") if c in df.columns]
if groups:
    fig, axes = plt.subplots(1, len(groups), figsize=(4.0 * len(groups), 3.6))
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, groups):
        r = df.groupby(g)["_khong_hl"].mean().sort_values() * 100
        ax.bar([vn(i) for i in r.index], r.values, color=BLUE, width=0.55)
        for i, v in enumerate(r.values):
            ax.text(i, v + 2, "%.0f%%" % v, ha="center", fontsize=9.5, color=INK2)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(vn(g), loc="left", fontsize=11, pad=8)
        ax.tick_params(axis="x", labelsize=9.5)
        style(ax, ygrid=True)
    axes[0].set_ylabel("Tỷ lệ không hài lòng")
    fig.suptitle("Tỷ lệ không hài lòng theo từng nhóm khách hàng",
                 x=0.012, ha="left", fontsize=12.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "eda_2_ty_le_theo_nhom.png")
    for g in groups:
        r = df.groupby(g)["_khong_hl"].mean() * 100
        N("Theo %s, chênh lệch tỷ lệ không hài lòng giữa nhóm cao nhất (%s: %.1f%%) "
          "và thấp nhất (%s: %.1f%%) là %.1f điểm phần trăm."
          % (vn(g).lower(), vn(r.idxmax()), r.max(), vn(r.idxmin()), r.min(),
             r.max() - r.min()))

# ======================================================================
# H3. Diem trung binh tung hang muc theo nhom  (bieu do chinh)
# ======================================================================
if SURVEY:
    m = df.groupby(TARGET)[SURVEY].mean().T
    m["gap"] = (m[POS] - m[NEG]).abs()
    m = m.sort_values("gap")
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(m) + 1.9))
    ax.barh(y + 0.19, m[POS], height=0.34, color=BLUE, label="Hài lòng")
    ax.barh(y - 0.19, m[NEG], height=0.34, color=ORANGE,
            label="Không hài lòng / trung lập")
    ax.set_yticks(y, [vn(i) for i in m.index], fontsize=9.5)
    ax.set_xlabel("Điểm đánh giá trung bình (thang 0–5)")
    ax.set_xlim(0, 5.3)
    ax.set_title("Điểm đánh giá trung bình theo từng hạng mục dịch vụ",
                 loc="left", pad=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    style(ax, xgrid=True)
    save(fig, "eda_3_diem_tung_hang_muc.png")
    top = m.sort_values("gap", ascending=False).head(3)
    N("Ba hạng mục phân biệt hai nhóm rõ nhất: %s."
      % ", ".join("%s (chênh %.2f điểm)" % (vn(i), r["gap"]) for i, r in top.iterrows()))
    # doi chieu voi do quan trong that cua mo hinh, neu co model_meta.json
    try:
        import json
        mp = ROOT / "models" / "model_meta.json"
        if mp.exists():
            tf = [f["name"] for f in json.loads(mp.read_text(encoding="utf-8"))["top_features"]]
            trung = [vn(c) for c in top.index if c in tf[:6]]
            if trung:
                N("Đối chiếu với độ quan trọng thực tế của mô hình: %s cũng nằm trong "
                  "nhóm đặc trưng ảnh hưởng mạnh nhất, cho thấy phân tích mô tả và mô "
                  "hình nhất quán với nhau." % ", ".join(trung))
            else:
                N("Lưu ý: những hạng mục chênh lệch điểm lớn nhất ở đây KHÔNG trùng với "
                  "nhóm đặc trưng quan trọng nhất của mô hình (%s). Chênh lệch trung "
                  "bình chỉ phản ánh quan hệ đơn biến, còn mô hình khai thác cả tương "
                  "tác giữa các đặc trưng." % ", ".join(vn(c) for c in tf[:3]))
    except Exception:
        pass
    low = m.sort_values("gap").head(3)
    N("Ngược lại, %s gần như không phân biệt được hai nhóm — điểm trung bình của "
      "khách hài lòng và không hài lòng chênh nhau dưới %.2f điểm."
      % (", ".join(vn(i) for i in low.index), low["gap"].max()))

# ======================================================================
# H4. Ty le khong hai long theo do tuoi
# ======================================================================
if "Age" in df.columns:
    bins = list(range(0, 91, 10))
    df["_nhom_tuoi"] = pd.cut(df["Age"], bins=bins,
                              labels=["%d–%d" % (b, b + 9) for b in bins[:-1]])
    r = df.groupby("_nhom_tuoi", observed=True)["_khong_hl"].agg(["mean", "size"])
    r = r[r["size"] >= 50]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.plot(range(len(r)), r["mean"] * 100, color=BLUE, linewidth=2,
            marker="o", markersize=7, markerfacecolor=BLUE,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.axhline(df["_khong_hl"].mean() * 100, color=INK3, linewidth=1,
               linestyle=(0, (4, 3)))
    ax.text(len(r) - 0.5, df["_khong_hl"].mean() * 100 + 2, "trung bình chung",
            ha="right", fontsize=9, color=INK3)
    lo, hi = r["mean"].idxmin(), r["mean"].idxmax()
    for lab in (lo, hi):
        i = list(r.index).index(lab)
        ax.annotate("%.0f%%" % (r["mean"][lab] * 100), (i, r["mean"][lab] * 100),
                    textcoords="offset points", xytext=(0, 12), ha="center",
                    fontsize=9.5, color=INK)
    ax.set_xticks(range(len(r)), list(r.index))
    ax.set_xlabel("Nhóm tuổi")
    ax.set_ylabel("Tỷ lệ không hài lòng (%)")
    ax.set_title("Tỷ lệ không hài lòng theo độ tuổi", loc="left", pad=12)
    style(ax, ygrid=True)
    save(fig, "eda_4_theo_do_tuoi.png")
    N("Quan hệ giữa tuổi và sự hài lòng không tuyến tính: nhóm %s có tỷ lệ không hài "
      "lòng thấp nhất (%.1f%%) còn nhóm %s cao nhất (%.1f%%). Logistic Regression chỉ "
      "dùng tuổi qua một hệ số duy nhất (tăng hoặc giảm đều theo tuổi) nên không thể "
      "hiện được hình dạng lên – xuống này; đây là một hạn chế của mô hình. Nếu cần, "
      "có thể chia tuổi thành nhóm trước khi đưa vào mô hình để khắc phục."
      % (lo, r["mean"][lo] * 100, hi, r["mean"][hi] * 100))

# ======================================================================
# H5. Tuong quan giua cac hang muc dich vu
# ======================================================================
if len(SURVEY) >= 4:
    corr = df[SURVEY].corr()
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.52 * n + 3.4, 0.46 * n + 2.6))
    im = ax.imshow(corr, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(n), [vn(c) for c in corr.columns],
                  rotation=42, ha="right", fontsize=8.5)
    ax.set_yticks(range(n), [vn(c) for c in corr.index], fontsize=8.5)
    for i in range(n):
        for j in range(n):
            v = corr.iloc[i, j]
            if abs(v) >= 0.45:
                ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=7.4,
                        color="#ffffff" if abs(v) > 0.7 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8.5)
    ax.set_title("Tương quan giữa các hạng mục đánh giá dịch vụ", loc="left", pad=12)
    style(ax)
    save(fig, "eda_5_tuong_quan.png")
    cc = corr.where(~np.eye(n, dtype=bool)).abs().stack().sort_values(ascending=False)
    (a, b_), v = cc.index[0], cc.iloc[0]
    tb = cc.mean()
    if v >= 0.6:
        hq = ("Mức tương quan này là cao, nên nhiều hạng mục mang thông tin trùng lặp. "
              "Hệ quả: khi đo permutation importance, xáo trộn một cột thì các cột còn "
              "lại vẫn bù được, làm độ quan trọng tuyệt đối trông nhỏ — phải đọc theo "
              "thứ hạng chứ không theo giá trị.")
    elif v >= 0.3:
        hq = ("Mức tương quan ở mức trung bình, các hạng mục có trùng lặp thông tin "
              "nhưng không nhiều.")
    else:
        hq = ("Mức tương quan thấp, các hạng mục gần như độc lập với nhau, nên mỗi cột "
              "đóng góp thông tin riêng.")
    N("Cặp hạng mục tương quan mạnh nhất là %s và %s (hệ số %.2f); trung bình các cặp "
      "là %.2f. %s" % (vn(a), vn(b_), v, tb, hq))

# ======================================================================
# H6. Ty le khong hai long theo muc do tre gio
# ======================================================================
dcol = next((c for c in df.columns if "Departure Delay" in c), None)
if dcol:
    edges = [-1, 0, 5, 15, 30, 60, 120, 10 ** 6]
    labs = ["Đúng giờ", "1–5", "6–15", "16–30", "31–60", "61–120", "> 120"]
    df["_tre"] = pd.cut(df[dcol], bins=edges, labels=labs)
    r = df.groupby("_tre", observed=True)["_khong_hl"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(range(len(r)), r["mean"] * 100, color=BLUE, width=0.58)
    for i, (v, s_) in enumerate(zip(r["mean"] * 100, r["size"])):
        ax.text(i, v + 1.6, "%.0f%%" % v, ha="center", fontsize=9.5, color=INK2)
        ax.text(i, -6, "n=%s" % f"{s_:,}".replace(",", "."), ha="center",
                fontsize=8, color=INK3)
    ax.set_xticks(range(len(r)), list(r.index))
    ax.set_xlabel("Số phút trễ giờ khởi hành")
    ax.set_ylabel("Tỷ lệ không hài lòng (%)")
    ax.set_ylim(-9, max(r["mean"] * 100) * 1.22)
    ax.set_title("Tỷ lệ không hài lòng theo mức độ trễ chuyến", loc="left", pad=12)
    style(ax, ygrid=True)
    save(fig, "eda_6_tre_gio.png")
    gap_tre = (r["mean"].iloc[-1] - r["mean"].iloc[0]) * 100
    if gap_tre < 10:
        kl = ("Chênh lệch rất nhỏ: trễ chuyến gần như không ảnh hưởng tới mức hài lòng "
              "trong bộ dữ liệu này.")
    elif gap_tre < 25:
        kl = ("Chênh lệch ở mức vừa phải: trễ chuyến có ảnh hưởng nhưng không phải yếu "
              "tố quyết định.")
    else:
        kl = "Chênh lệch lớn: trễ chuyến là một yếu tố đáng kể."
    N("Theo mức độ trễ chuyến, tỷ lệ không hài lòng đi từ %.1f%% ở nhóm đúng giờ lên "
      "%.1f%% ở nhóm trễ trên 2 tiếng, tức chênh %.1f điểm phần trăm. %s"
      % (r["mean"].iloc[0] * 100, r["mean"].iloc[-1] * 100, gap_tre, kl))

# ======================================================================
# H7. Ty le gia tri 0 = "khong ap dung"
# ======================================================================
if SURVEY:
    z = (df[SURVEY] == 0).mean().sort_values() * 100
    z = z[z > 0]
    if len(z):
        fig, ax = plt.subplots(figsize=(7.4, 0.36 * len(z) + 1.9))
        ax.barh([vn(i) for i in z.index], z.values, color=AQUA, height=0.6)
        for i, v in enumerate(z.values):
            ax.text(v + z.max() * 0.02, i, "%.2f%%" % v, va="center",
                    fontsize=9, color=INK2)
        ax.set_xlim(0, z.max() * 1.2)
        ax.set_xlabel("Tỷ lệ bản ghi có giá trị 0")
        ax.set_title("Tỷ lệ giá trị 0 — “không áp dụng” — ở từng hạng mục",
                     loc="left", pad=12)
        style(ax, xgrid=True)
        save(fig, "eda_7_gia_tri_khong.png")
        tong0 = (df[SURVEY] == 0).sum().sum() / (len(df) * len(SURVEY)) * 100
        N("Giá trị 0 trong các cột khảo sát mang nghĩa “không áp dụng” chứ không phải "
          "“tệ nhất”. Hạng mục có nhiều giá trị 0 nhất là %s (%.2f%%); tổng thể chiếm "
          "%.2f%% số ô. Vì điểm 0 không cùng thang đo với 1–5, đây là chi tiết cần nêu "
          "trong báo cáo và cần thử nghiệm cả hai cách xử lý (giữ nguyên, hoặc coi là "
          "giá trị khuyết) rồi chọn theo kết quả thực nghiệm."
          % (vn(z.idxmax()), z.max(), tong0))

# ======================================================================
# NHAN XET
# ======================================================================
out = LOGDIR / "nhan_xet_eda.txt"
lines = ["NHAN XET TU PHAN TICH KHAM PHA DU LIEU",
         "=" * 70,
         "Nguon: %s  (%d ban ghi)" % (src.name, len(df)), ""]
for i, s in enumerate(notes, 1):
    lines.append("%d. %s" % (i, textwrap.fill(s, 86, subsequent_indent="   ")))
    lines.append("")
out.write_text("\n".join(lines), encoding="utf-8")

print("\nDa tao %d bieu do va file nhan xet: %s" % (7, out.name))
print("\n" + "\n".join(lines[4:]))
