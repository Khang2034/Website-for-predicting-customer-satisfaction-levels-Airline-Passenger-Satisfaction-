# Dự đoán sự hài lòng của hành khách hàng không

Đồ án xây dựng một website dự báo **sự hài lòng của khách hàng** (hài lòng / trung lập hoặc không hài lòng) dựa trên bộ dữ liệu **Airline Passenger Satisfaction** (Kaggle), sử dụng mô hình Machine Learning **Logistic Regression** (hồi quy logistic).

## 1. Bài toán

- **Đầu vào**: thông tin chuyến bay và khảo sát dịch vụ của một hành khách (giới tính, loại khách hàng, hạng ghế, các điểm đánh giá dịch vụ 0–5, thời gian delay, ...).
- **Đầu ra**: dự đoán khách hàng thuộc lớp `satisfied` (hài lòng) hay `neutral or dissatisfied` (trung lập/không hài lòng), kèm xác suất.
- **Mô hình sử dụng**: chỉ dùng một thuật toán là **Logistic Regression**. Đồ án không so sánh nhiều thuật toán; script huấn luyện chỉ dùng cross-validation để chọn tham số điều chuẩn `C` và ngưỡng quyết định cho Logistic Regression.

## 2. Cấu trúc thư mục

```
do-an-2/
├── run.py                      # Điểm khởi chạy web duy nhất (python run.py)
├── requirements.txt
├── README.md
├── .gitignore
│
├── app/                        # Toàn bộ ứng dụng web (Flask)
│   ├── __init__.py             # create_app() - khởi tạo Flask app, đăng ký route
│   ├── routes.py                # Các route: /, /api/predict, /health
│   ├── predictor.py             # Nạp model.joblib + model_meta.json, tiền xử lý, dự đoán
│   ├── auth/                   # (để trống) đăng nhập, phân quyền
│   ├── templates/index.html
│   └── static/css/style.css
│
├── ml/                         # Phần huấn luyện mô hình
│   ├── train_model.py          # Script chính: tiền xử lý, train Logistic Regression, chọn ngưỡng,
│   │                            # đánh giá trên test, vẽ hình, xuất file cho web
│   ├── check_data.py           # Kiểm tra dữ liệu trước khi train (thiếu dữ liệu, trùng lặp,
│   │                            # mất cân bằng nhãn, cột nên bỏ, rò rỉ dữ liệu, lệch phân phối)
│   └── eda/                    # (để trống) phân tích khám phá dữ liệu
│
├── models/                     # Mô hình đã huấn luyện
│   ├── model.joblib             # Pipeline hoàn chỉnh (impute + encode + model)
│   └── model_meta.json          # Metadata: tên cột, giá trị hợp lệ, ngưỡng, chỉ số đánh giá
│
├── data/
│   ├── raw/                    # train.csv, test.csv (dữ liệu gốc từ Kaggle)
│   └── processed/               # (để trống) dữ liệu đã xử lý
│
├── outputs/
│   ├── figures/                 # hinh_confusion.png, hinh_importance.png, hinh_he_so.png
│   └── logs/                    # ket_qua.txt, sanity_check.csv
│
├── instance/                   # (để trống) file SQLite sẽ nằm ở đây
├── tests/                       # (để trống) kiểm thử
├── tools/
│   ├── check_stack.py           # Kiểm tra stack web, cách nạp model, rủi ro thường gặp
│   └── kiem_tra_web.py          # Đối chiếu kết quả web (/api/predict) với sanity_check.csv
├── deploy/                      # (để trống) cấu hình triển khai
│
└── docs/
    ├── de-cuong/                 # file .docx/.pdf đề cương
    ├── bao-cao/                  # (để trống) báo cáo chính
    └── hinh-anh/                 # (để trống) ảnh chụp màn hình cho báo cáo
```

## 3. Quy trình thực hiện

1. **`ml/check_data.py`** — đọc `data/raw/train.csv`/`test.csv`, rà soát: cột nhãn, mất cân bằng lớp, dữ liệu thiếu, trùng lặp, cột nên bỏ (ID, hằng số), cột nghi ngờ rò rỉ dữ liệu (leakage), lệch phân phối giữa train/test (PSI). Chỉ đọc, không ghi file.
2. **`ml/train_model.py`** — huấn luyện mô hình:
   - Tự động phát hiện cột nhãn (`satisfaction`) và lớp cần phát hiện (`neutral or dissatisfied`).
   - Phân loại cột số / cột hạng mục / cột khảo sát (thang điểm 0–5).
   - Thử nghiệm xem có nên coi giá trị `0` trong cột khảo sát là "thiếu dữ liệu" hay giữ nguyên.
   - Huấn luyện mô hình **Logistic Regression** (cột số chuẩn hóa bằng `StandardScaler`, cột hạng mục mã hóa One-Hot) và chọn tham số `C` trong {0.01, 0.1, 1, 10} bằng `cross_val_score` (ROC-AUC).
   - Chọn ngưỡng quyết định tối ưu F1 bằng cross-validation (không dùng tập test để tránh rò rỉ).
   - Huấn luyện lại Logistic Regression với `C` đã chọn trên toàn bộ tập train, đánh giá trên tập test.
   - Tính độ quan trọng của từng yếu tố (permutation importance), in và vẽ **hệ số** của Logistic Regression, vẽ ma trận nhầm lẫn.
   - Xuất `models/model.joblib`, `models/model_meta.json`, `outputs/logs/sanity_check.csv` để phần web sử dụng.
3. **`app/` (Flask) + `run.py`** — backend/frontend của website: `app/predictor.py` nạp `models/model.joblib` một lần khi khởi động, `app/routes.py` sinh form nhập liệu dựa trên `model_meta.json`, nhận dữ liệu người dùng nhập và trả về dự đoán + xác suất. Chạy bằng `python run.py`.
4. **`tools/kiem_tra_web.py`** — gọi `/api/predict` trên web đang chạy với 5 dòng mẫu trong `outputs/logs/sanity_check.csv`, so sánh xác suất/nhãn trả về với kết quả lúc huấn luyện.
5. **`tools/check_stack.py`** — công cụ hỗ trợ kiểm tra: framework web đang dùng, model được nạp ở đâu (phải nạp một lần ở cấp module, không nạp lại mỗi request), có tiền xử lý thủ công ngoài Pipeline hay không, có bật `debug=True` hay lộ secret hay không.

## 4. Kết quả huấn luyện hiện tại

Theo `models/model_meta.json` / `outputs/logs/ket_qua.txt` (chạy trên 103.904 dòng train, 25.976 dòng test):

- **Mô hình**: Logistic Regression (phạt L2, solver `lbfgs`).
- **Xử lý số 0 trong cột khảo sát** (ROC-AUC, cross-validation): giữ nguyên 0 → 0.9264; coi 0 là "không áp dụng" rồi điền trung vị → **0.9527**. Chọn cách thứ hai.
- **Chọn tham số C** (ROC-AUC, cross-validation):

| C | ROC-AUC |
|---|---|
| 0.01 | 0.9508 |
| **0.1** (được chọn) | **0.9527** |
| 1 | 0.9527 |
| 10 | 0.9527 |

  Từ C = 0.1 trở lên kết quả gần như không đổi, nên chọn C nhỏ nhất (mô hình đơn giản hơn).
- **Ngưỡng quyết định**: 0.4396 (tối ưu F1 trên train bằng cross-validation)
- **Kết quả trên tập test**:

| Chỉ số | Giá trị |
|---|---|
| ROC-AUC | 0.9539 |
| PR-AUC | 0.9624 |
| Accuracy | 0.8855 (baseline nếu đoán 1 lớp: 0.5610) |
| Precision (lớp "neutral or dissatisfied") | 0.8821 |
| Recall (lớp "neutral or dissatisfied") | 0.9187 |
| F1 (lớp "neutral or dissatisfied") | 0.9000 |

Ma trận nhầm lẫn (ngưỡng 0.44): 9.613 khách hài lòng đoán đúng, 1.790 khách hài lòng bị đoán nhầm là không hài lòng, 1.185 khách không hài lòng bị bỏ sót, 13.388 khách không hài lòng đoán đúng.

- **5 yếu tố ảnh hưởng mạnh nhất đến sự hài lòng** (permutation importance):
  1. Type of Travel
  2. Online boarding
  3. Inflight wifi service
  4. Customer Type
  5. Class

- **Hệ số Logistic Regression** (hệ số > 0 làm tăng khả năng *không hài lòng*): đi công việc cá nhân (Personal Travel) +2.93, khách không trung thành (disloyal) +2.33, hạng Eco Plus +1.07, hạng Eco +0.89; điểm Online boarding −1.13, Inflight wifi service −1.00, Checkin service −0.42, On-board service −0.41 (điểm càng cao khách càng dễ hài lòng). Xem `outputs/figures/hinh_he_so.png`.

## 5. Cách cài đặt và chạy lại

Yêu cầu: Python 3.11/3.12.

```bash
# 0. Cài thư viện
pip install -r requirements.txt

# 1. Kiểm tra dữ liệu (tuỳ chọn, chỉ đọc)
python ml/check_data.py

# 2. Huấn luyện mô hình, xuất file cho web (khoảng 2-5 phút)
python ml/train_model.py

# 3. Kiểm tra stack và cách nạp model trước khi chạy web (tuỳ chọn)
python tools/check_stack.py

# 4. Chạy web
python run.py
# Mở trình duyệt: http://127.0.0.1:5000

# 5. Kiểm thử: đối chiếu kết quả web với kết quả lúc huấn luyện
# (mở cửa sổ khác, giữ nguyên server ở bước 4 đang chạy)
python tools/kiem_tra_web.py
```

## 6. Việc còn cần hoàn thiện

- Đăng nhập và phân quyền (`app/auth/`).
- Cơ sở dữ liệu lưu lịch sử dự đoán (SQLite trong `instance/`).
- Trang thống kê.
- Dự đoán hàng loạt từ file CSV.
- Kiểm thử tự động (`tests/`).
- Báo cáo (`docs/bao-cao/`) và triển khai (`deploy/`).

## 7. Tài khoản demo

Tài khoản có sẵn trong `instance/app.db` (đặt lại ngày 17/12/2026):

| Tên đăng nhập | Mật khẩu | Vai trò |
| --- | --- | --- |
| `user1` | `user1@2026` | quản trị |
