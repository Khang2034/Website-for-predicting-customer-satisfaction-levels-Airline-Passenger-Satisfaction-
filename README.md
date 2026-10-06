# Dự đoán sự hài lòng của hành khách hàng không

Đồ án xây dựng một website dự báo **sự hài lòng của khách hàng** (hài lòng / trung lập hoặc không hài lòng) dựa trên bộ dữ liệu **Airline Passenger Satisfaction** (Kaggle), sử dụng các mô hình Machine Learning.

## 1. Bài toán

- **Đầu vào**: thông tin chuyến bay và khảo sát dịch vụ của một hành khách (giới tính, loại khách hàng, hạng ghế, các điểm đánh giá dịch vụ 0–5, thời gian delay, ...).
- **Đầu ra**: dự đoán khách hàng thuộc lớp `satisfied` (hài lòng) hay `neutral or dissatisfied` (trung lập/không hài lòng), kèm xác suất.
- **Mô hình đề xuất trong đề bài**: Logistic Regression, Decision Tree, Random Forest. Script huấn luyện trong đồ án so sánh cả 3 mô hình này, có thử thêm HistGradientBoosting làm mô hình mở rộng, và tự động chọn mô hình tốt nhất bằng cross-validation.

## 2. Cấu trúc thư mục

```
do an 2/
├── train.csv, test.csv        # Dữ liệu gốc từ Kaggle (không commit lên git nếu file lớn)
├── check_data.py              # Kiểm tra dữ liệu trước khi train (thiếu dữ liệu, trùng lặp,
│                               # mất cân bằng nhãn, cột nên bỏ, rò rỉ dữ liệu, lệch phân phối train/test)
├── train_model.py             # Script chính: tiền xử lý, so sánh mô hình, chọn ngưỡng quyết định,
│                               # đánh giá trên test, vẽ hình, xuất file cho web
├── model.joblib                # Pipeline hoàn chỉnh (impute + encode + model) đã huấn luyện
├── model_meta.json             # Metadata: tên cột, giá trị hợp lệ, ngưỡng, chỉ số đánh giá
├── sanity_check.csv            # 5 dòng mẫu + kết quả mong đợi, dùng để đối chiếu với web
├── ket_qua.txt                 # Toàn bộ log của lần chạy train_model.py, dùng để viết báo cáo
├── hinh_confusion.png          # Ma trận nhầm lẫn
├── hinh_importance.png         # Biểu đồ mức độ quan trọng của từng yếu tố
├── check_stack.py              # Kiểm tra stack web (framework, cách nạp model, rủi ro thường gặp)
├── server.py                   # (đang xây dựng) Backend phục vụ web, sẽ nạp model.joblib để dự đoán
├── templates/index.html        # (đang xây dựng) Giao diện nhập liệu và hiển thị kết quả
├── static/style.css            # (đang xây dựng) Style cho giao diện
└── kiem_tra_web.py             # (đang xây dựng) Script kiểm thử kết quả web so với sanity_check.csv
```

## 3. Quy trình thực hiện

1. **`check_data.py`** — đọc `train.csv`/`test.csv`, rà soát: cột nhãn, mất cân bằng lớp, dữ liệu thiếu, trùng lặp, cột nên bỏ (ID, hằng số), cột nghi ngờ rò rỉ dữ liệu (leakage), lệch phân phối giữa train/test (PSI). Chỉ đọc, không ghi file.
2. **`train_model.py`** — huấn luyện mô hình:
   - Tự động phát hiện cột nhãn (`satisfaction`) và lớp cần phát hiện (`neutral or dissatisfied`).
   - Phân loại cột số / cột hạng mục / cột khảo sát (thang điểm 0–5).
   - Thử nghiệm xem có nên coi giá trị `0` trong cột khảo sát là "thiếu dữ liệu" hay giữ nguyên.
   - So sánh 4 mô hình (Logistic Regression, Decision Tree, Random Forest — 3 mô hình theo đề bài — và HistGradientBoosting mở rộng) bằng `cross_val_score` (ROC-AUC).
   - Chọn ngưỡng quyết định tối ưu F1 bằng cross-validation (không dùng tập test để tránh rò rỉ).
   - Huấn luyện lại mô hình tốt nhất trên toàn bộ tập train, đánh giá trên tập test.
   - Tính độ quan trọng của từng yếu tố (permutation importance), vẽ ma trận nhầm lẫn và biểu đồ importance.
   - Xuất `model.joblib`, `model_meta.json`, `sanity_check.csv` để phần web sử dụng.
3. **`server.py` + `templates/` + `static/`** — backend/frontend của website (dự kiến dùng Flask, theo gợi ý trong `check_stack.py`): nạp `model.joblib` một lần khi khởi động, sinh form nhập liệu dựa trên `model_meta.json`, nhận dữ liệu người dùng nhập và trả về dự đoán + xác suất. **Phần này hiện đang được xây dựng, chưa hoàn thiện.**
4. **`kiem_tra_web.py`** — dự kiến dùng để so sánh kết quả dự đoán trên web với `sanity_check.csv`, đảm bảo kết quả khớp với script huấn luyện.
5. **`check_stack.py`** — công cụ hỗ trợ kiểm tra: framework web đang dùng, model được nạp ở đâu (phải nạp một lần ở cấp module, không nạp lại mỗi request), có tiền xử lý thủ công ngoài Pipeline hay không, có bật `debug=True` hay lộ secret hay không.

## 4. Kết quả huấn luyện hiện tại

Theo `model_meta.json` / `ket_qua.txt` (chạy trên 103.904 dòng train, 25.976 dòng test):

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

> Lưu ý: `train_model.py` tự cảnh báo ROC-AUC > 0.995 là bất thường cao, nên khi viết báo cáo cần kiểm tra và giải thích thêm khả năng rò rỉ dữ liệu.

- **5 yếu tố ảnh hưởng mạnh nhất đến sự hài lòng** (permutation importance):
  1. Inflight wifi service
  2. Type of Travel
  3. Customer Type
  4. Online boarding
  5. Baggage handling

## 5. Cách chạy lại

Yêu cầu: Python 3.11/3.12, các thư viện `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib` (đồ án chưa có `requirements.txt`, nên tạo bằng `pip freeze > requirements.txt` trước khi nộp).

```bash
# 1. Kiểm tra dữ liệu (tuỳ chọn, chỉ đọc)
python check_data.py

# 2. Huấn luyện mô hình, xuất file cho web (khoảng 2-5 phút)
python train_model.py

# 3. Kiểm tra stack và cách nạp model trước khi chạy web
python check_stack.py

# 4. Chạy web (khi server.py hoàn thiện)
python server.py
```

## 6. Việc còn cần hoàn thiện

- Viết `server.py` bằng Flask: nạp `model.joblib` một lần ở cấp module, đọc `model_meta.json` để sinh form nhập liệu đúng theo `feature_order`, dự đoán bằng `predict_proba` và so ngưỡng trong `threshold`.
- Hoàn thiện giao diện `templates/index.html` và `static/style.css`.
- Viết `kiem_tra_web.py` để đối chiếu kết quả dự đoán trên web với `sanity_check.csv` (phải khớp tuyệt đối `expected_proba`).
- Tạo `requirements.txt` và (nếu dùng git) thêm `.gitignore` để tránh commit dữ liệu lớn (`train.csv`, `test.csv`) và môi trường ảo.
