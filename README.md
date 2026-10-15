# Dự đoán sự hài lòng của hành khách hàng không

Đồ án xây dựng một website dự báo **sự hài lòng của khách hàng** (hài lòng / trung lập hoặc không hài lòng) dựa trên bộ dữ liệu **Airline Passenger Satisfaction** (Kaggle), sử dụng các mô hình Machine Learning.

## 1. Bài toán

- **Đầu vào**: thông tin chuyến bay và khảo sát dịch vụ của một hành khách (giới tính, loại khách hàng, hạng ghế, các điểm đánh giá dịch vụ 0–5, thời gian delay, ...).
- **Đầu ra**: dự đoán khách hàng thuộc lớp `satisfied` (hài lòng) hay `neutral or dissatisfied` (trung lập/không hài lòng), kèm xác suất.
- **Mô hình đề xuất trong đề bài**: Logistic Regression, Decision Tree, Random Forest. Script huấn luyện trong đồ án so sánh cả 3 mô hình này, có thử thêm HistGradientBoosting làm mô hình mở rộng, và tự động chọn mô hình tốt nhất bằng cross-validation.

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
│   ├── train_model.py          # Script chính: tiền xử lý, so sánh mô hình, chọn ngưỡng,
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
│   ├── figures/                 # hinh_confusion.png, hinh_importance.png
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
   - So sánh 4 mô hình (Logistic Regression, Decision Tree, Random Forest — 3 mô hình theo đề bài — và HistGradientBoosting mở rộng) bằng `cross_val_score` (ROC-AUC).
   - Chọn ngưỡng quyết định tối ưu F1 bằng cross-validation (không dùng tập test để tránh rò rỉ).
   - Huấn luyện lại mô hình tốt nhất trên toàn bộ tập train, đánh giá trên tập test.
   - Tính độ quan trọng của từng yếu tố (permutation importance), vẽ ma trận nhầm lẫn và biểu đồ importance.
   - Xuất `models/model.joblib`, `models/model_meta.json`, `outputs/logs/sanity_check.csv` để phần web sử dụng.
3. **`app/` (Flask) + `run.py`** — backend/frontend của website: `app/predictor.py` nạp `models/model.joblib` một lần khi khởi động, `app/routes.py` sinh form nhập liệu dựa trên `model_meta.json`, nhận dữ liệu người dùng nhập và trả về dự đoán + xác suất. Chạy bằng `python run.py`.
4. **`tools/kiem_tra_web.py`** — gọi `/api/predict` trên web đang chạy với 5 dòng mẫu trong `outputs/logs/sanity_check.csv`, so sánh xác suất/nhãn trả về với kết quả lúc huấn luyện.
5. **`tools/check_stack.py`** — công cụ hỗ trợ kiểm tra: framework web đang dùng, model được nạp ở đâu (phải nạp một lần ở cấp module, không nạp lại mỗi request), có tiền xử lý thủ công ngoài Pipeline hay không, có bật `debug=True` hay lộ secret hay không.

## 4. Kết quả huấn luyện hiện tại

Theo `models/model_meta.json` / `outputs/logs/ket_qua.txt` (chạy trên 103.904 dòng train, 25.976 dòng test):

- **So sánh mô hình (ROC-AUC, cross-validation)**:

| Mô hình | ROC-AUC |
|---|---|
| Logistic Regression | 0.9264 |
| Decision Tree | 0.9477 |
| Random Forest | 0.9915 |
| HistGradientBoosting (mở rộng) | 0.9936 |

- **Mô hình tốt nhất**: HistGradientBoosting
- **Ngưỡng quyết định**: 0.5011 (gần 0.5 nên không cần tinh chỉnh thêm)
- **Kết quả trên tập test**:

| Chỉ số | Giá trị |
|---|---|
| ROC-AUC | 0.9952 |
| PR-AUC | 0.9962 |
| Accuracy | 0.9639 (baseline nếu đoán 1 lớp: 0.5610) |
| Precision (lớp "neutral or dissatisfied") | 0.9562 |
| Recall (lớp "neutral or dissatisfied") | 0.9805 |
| F1 (lớp "neutral or dissatisfied") | 0.9682 |

> Lưu ý: `ml/train_model.py` tự cảnh báo ROC-AUC > 0.995 là bất thường cao, nên khi viết báo cáo cần kiểm tra và giải thích thêm khả năng rò rỉ dữ liệu.

- **5 yếu tố ảnh hưởng mạnh nhất đến sự hài lòng** (permutation importance):
  1. Inflight wifi service
  2. Type of Travel
  3. Customer Type
  4. Online boarding
  5. Baggage handling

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
