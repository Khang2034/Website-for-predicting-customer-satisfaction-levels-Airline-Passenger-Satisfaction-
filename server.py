import pandas as pd, numpy as np

df = pd.read_csv("data.csv")
TARGET = "satisfaction"   # đổi thành tên cột nhãn của bạn

# 1. Tổng quan
print(df.shape)
print(df.dtypes)
print(df.head())

# 2. Thiếu dữ liệu
miss = df.isna().mean().sort_values(ascending=False)
print(miss[miss > 0])            # >40% thì cân nhắc bỏ cột

# 3. Trùng lặp
print("duplicate rows:", df.duplicated().sum())

# 4. Mất cân bằng nhãn  <-- xem kỹ cái này
print(df[TARGET].value_counts(normalize=True))

# 5. Cột vô dụng: hằng số hoặc gần như ID
for c in df.columns:
    n = df[c].nunique()
    if n <= 1:
        print("CONSTANT:", c)
    elif df[c].dtype == "object" and n > 0.9 * len(df):
        print("ID-LIKE (nên bỏ):", c)

# 6. Categorical có bao nhiêu mức (cardinality cao -> one-hot nổ chiều)
cat = df.select_dtypes("object").columns
print(df[cat].nunique().sort_values(ascending=False))

# 7. Phân bố số + outlier
print(df.describe().T[["mean", "std", "min", "50%", "max"]])
