# Hướng dẫn chi tiết cách hoạt động của từng file

Mỗi file dưới đây được mô tả theo 3 ý: **Vai trò** (nó làm gì), **Xuất ra** (nó tạo ra cái gì — file, response HTTP, biến, log...), **Để làm gì** (cái xuất ra đó được ai/cái gì dùng tiếp, và dùng vào việc gì).

Giải thích thuật ngữ ML xem ở [THUAT_NGU.md](THUAT_NGU.md). Tổng quan đề tài và lệnh chạy nhanh xem ở [README.md](README.md).

---

## 0. Sơ đồ tổng thể — ai xuất ra cái gì cho ai

```
data/raw/*.csv ──> ml/check_data.py ──> cảnh báo (console) ──> người đọc, quyết định có train không
data/raw/*.csv ──> ml/train_model.py ──> models/*, outputs/* ──> app/predictor.py đọc lại + báo cáo dùng hình/log

run.py ──> app/__init__.py ──> app/routes.py ──> app/predictor.py ──> models/* (đọc)
                                     │
                                     ▼
                      HTML (app/templates/index.html + app/static/css/style.css)
                      hoặc JSON (/api/predict, /health)
                                     │
                                     ▼
                              trình duyệt / tools/kiem_tra_web.py
```

---

## 1. Thư mục gốc

### `run.py`
- **Vai trò**: điểm khởi chạy web duy nhất.
- **Xuất ra**: một server HTTP sống tại `http://127.0.0.1:5000` (gọi `create_app().run(...)`).
- **Để làm gì**: để người dùng mở trình duyệt vào địa chỉ đó, và để `tools/kiem_tra_web.py` có một server thật để gửi request HTTP tới.

### `requirements.txt`
- **Vai trò**: khai báo đúng thư viện + đúng phiên bản Python cần để project chạy được.
- **Xuất ra**: không xuất runtime gì, chỉ là file cấu hình tĩnh.
- **Để làm gì**: để `pip install -r requirements.txt` cài đủ môi trường trên máy khác (hoặc khi nộp bài), tránh thiếu thư viện hoặc lệch phiên bản gây lỗi.

### `.gitignore`
- **Vai trò**: khai báo file/thư mục không nên đưa vào git.
- **Xuất ra**: không xuất gì, chỉ ảnh hưởng hành vi của `git add`/`git status`.
- **Để làm gì**: để không commit nhầm cache Python, môi trường ảo, file `.env` chứa bí mật, hoặc file `.db` runtime trong `instance/`.

### `README.md`
- **Vai trò**: tài liệu tổng quan đề tài.
- **Xuất ra**: nội dung đọc được (mô tả bài toán, cấu trúc thư mục, kết quả huấn luyện, lệnh cài đặt/chạy).
- **Để làm gì**: để người mới (giảng viên, bạn cùng nhóm, chính bạn sau một thời gian) biết tổng thể dự án mà không phải đọc code.

### `THUAT_NGU.md`
- **Vai trò**: từ điển thuật ngữ ML dùng trong README.
- **Xuất ra**: danh sách định nghĩa (impute, one-hot, PSI, leakage, ROC-AUC...).
- **Để làm gì**: để đọc README/file này mà không hiểu một thuật ngữ thì tra ngay, không cần tìm ngoài.

---

## 2. `app/` — Ứng dụng web

### `app/__init__.py`
- **Vai trò**: "application factory" — hàm `create_app()` dựng một app Flask hoàn chỉnh.
- **Xuất ra**: một đối tượng `Flask` đã cấu hình (giới hạn upload 2 MB, đã gắn sẵn toàn bộ route).
- **Để làm gì**: để `run.py` dùng chạy server thật, và để `tools/kiem_tra_web.py`/`tests/` có thể tự tạo app riêng (qua `test_client()`) mà không cần mở cổng mạng thật.

### `app/routes.py`
- **Vai trò**: định nghĩa các route — nơi duy nhất "nói chuyện" với HTTP request/response.
- **Xuất ra**:
  - `GET/POST /` → trang HTML (render từ `index.html`).
  - `POST /api/predict` → JSON `{"probability_dissatisfied", "label", "threshold"}` hoặc lỗi 400.
  - `GET /health` → JSON `{"status", "model", "sklearn"}`.
  - Lỗi 413/500 → JSON lỗi gọn, không lộ stack trace.
- **Để làm gì**:
  - Trang HTML → người dùng xem và nhập form trên trình duyệt.
  - JSON của `/api/predict` → hệ thống khác gọi tự động, và `tools/kiem_tra_web.py` dùng để đối chiếu với kết quả train.
  - `/health` → kiểm tra nhanh server còn sống, hoặc để công cụ giám sát/triển khai (`deploy/`) ping định kỳ.

### `app/predictor.py`
- **Vai trò**: "bộ não" — nạp mô hình, biến dữ liệu thô thành dự đoán. Chạy 1 lần khi import, không chạy lại mỗi request.
- **Xuất ra** (đều là biến/hàm Python, không phải file):
  - `MODEL`, `META` — nạp từ `models/model.joblib` và `models/model_meta.json`.
  - `FIELDS` — danh sách mô tả 22 ô nhập (tên, loại, lựa chọn/giới hạn).
  - Hàm `parse_input(src)` → `(row, errors)`.
  - Hàm `predict(row)` → `(xác suất, nhãn)`.
  - Hàm `suggestions(row)` → danh sách gợi ý cải thiện.
- **Để làm gì**:
  - `FIELDS` → `routes.py` truyền cho `index.html` để vẽ form tự động, không cần sửa HTML khi đổi cột.
  - `parse_input`/`predict`/`suggestions` → `routes.py` gọi trong cả route `/` (form) và `/api/predict` (JSON), đảm bảo 2 đường vào dùng chung đúng một logic, không viết trùng 2 lần.

### `app/templates/index.html`
- **Vai trò**: giao diện nhập liệu và hiển thị kết quả (Jinja2 template).
- **Xuất ra**: mã HTML cuối cùng gửi về trình duyệt (route `/` render file này với dữ liệu từ `routes.py`).
- **Để làm gì**: để người dùng nhìn thấy form, bấm "Dự đoán", và thấy kết quả (% xác suất, thanh đo, gợi ý cải thiện) ngay trên trang, không cần gọi API tay.

### `app/static/css/style.css`
- **Vai trò**: định dạng giao diện (màu, bố cục, responsive).
- **Xuất ra**: file CSS được trình duyệt tải về qua `/static/css/style.css`.
- **Để làm gì**: để trang không hiển thị "chữ đen trên nền trắng không viền" — tạo giao diện có màu sắc, thẻ kết quả đổi màu theo cảnh báo/ổn, thanh đo trực quan.

### `app/auth/` *(trống, có `.gitkeep`)*
- **Vai trò**: chỗ dành cho đăng nhập/phân quyền (chưa làm).
- **Xuất ra**: hiện tại không có gì.
- **Để làm gì**: dự kiến sau này chứa logic xác thực user, decorator `@login_required` chặn route `/` và `/api/predict`.

---

## 3. `ml/` — Huấn luyện mô hình (chạy tay, không chạy khi web khởi động)

### `ml/check_data.py`
- **Vai trò**: rà soát dữ liệu trước khi train — chỉ đọc, không sửa file nào.
- **Xuất ra**: log cảnh báo in ra console (ví dụ: "Nhãn mất cân bằng", "Cột X nghi leakage", "PSI lệch 0.3").
- **Để làm gì**: để bạn biết nên bỏ cột nào, có cần xử lý mất cân bằng lớp không, có rò rỉ dữ liệu không — **trước khi** tốn thời gian train, tránh train xong mới phát hiện dữ liệu có vấn đề.

### `ml/train_model.py`
- **Vai trò**: script chính — tiền xử lý, so sánh mô hình, chọn ngưỡng, đánh giá, xuất toàn bộ file cho web và báo cáo dùng.
- **Xuất ra** (6 file, tất cả tự sinh, không viết tay):
  - `models/model.joblib`
  - `models/model_meta.json`
  - `outputs/figures/hinh_confusion.png`
  - `outputs/figures/hinh_importance.png`
  - `outputs/logs/sanity_check.csv`
  - `outputs/logs/ket_qua.txt`
- **Để làm gì** (từng file):
  - `model.joblib` → `app/predictor.py` nạp để dự đoán thật trên web.
  - `model_meta.json` → `app/predictor.py` dùng sinh form, validate, lấy ngưỡng quyết định.
  - `hinh_confusion.png`, `hinh_importance.png` → dán vào báo cáo (`docs/bao-cao/`) để minh họa kết quả.
  - `sanity_check.csv` → `tools/kiem_tra_web.py` dùng làm "đáp án" đối chiếu với web.
  - `ket_qua.txt` → trích số liệu (ROC-AUC, accuracy, bảng so sánh mô hình...) vào báo cáo mà không cần chạy lại script.

### `ml/eda/` *(trống, có `.gitkeep`)*
- **Vai trò**: chỗ dành cho phân tích khám phá dữ liệu (biểu đồ phân phối, tương quan...).
- **Xuất ra**: hiện tại không có gì.
- **Để làm gì**: dự kiến chứa notebook/script vẽ biểu đồ mô tả dữ liệu cho phần đầu báo cáo.

---

## 4. `models/` — Mô hình đã huấn luyện (do `ml/train_model.py` sinh ra)

### `models/model.joblib`
- **Vai trò**: lưu lại toàn bộ Pipeline đã huấn luyện (tiền xử lý + mô hình HistGradientBoosting) dưới dạng file nhị phân.
- **Xuất ra**: khi nạp lại (`joblib.load`), trả về một object Pipeline có thể gọi `.predict_proba(df)` ngay.
- **Để làm gì**: để `app/predictor.py` dự đoán mà không cần huấn luyện lại — huấn luyện 1 lần (vài chục giây), dùng lại mãi cho tới khi train lại.

### `models/model_meta.json`
- **Vai trò**: mô tả "hợp đồng" giữa mô hình và web — tên cột, giá trị hợp lệ, ngưỡng, điểm đánh giá.
- **Xuất ra**: dict JSON với các khóa `feature_order`, `categorical_choices`, `numeric_ranges`, `threshold`, `metrics_on_test`, `top_features`...
- **Để làm gì**: để `app/predictor.py` sinh form đúng, validate input đúng, dự đoán đúng thứ tự cột, và hiển thị điểm đánh giá mô hình trên trang — tất cả tự động theo dữ liệu thật, không viết cứng trong code web.

---

## 5. `data/` — Dữ liệu

### `data/raw/train.csv`, `data/raw/test.csv`
- **Vai trò**: dữ liệu gốc từ Kaggle (*Airline Passenger Satisfaction*), chưa qua xử lý.
- **Xuất ra**: 103.904 dòng (train) + 25.976 dòng (test), mỗi dòng là một khách hàng với các cột đánh giá dịch vụ.
- **Để làm gì**: `train.csv` để `ml/train_model.py` học mô hình; `test.csv` để đánh giá mô hình trên dữ liệu nó chưa từng thấy (đo khả năng tổng quát hóa thật).

### `data/processed/` *(trống, có `.gitkeep`)*
- **Vai trò**: chỗ dành cho dữ liệu đã qua làm sạch/xử lý.
- **Xuất ra**: hiện tại không có gì.
- **Để làm gì**: dự kiến chứa dữ liệu người dùng tải lên (tính năng "dự đoán hàng loạt từ CSV") sau khi đã làm sạch, hoặc cache một bước xử lý nặng.

---

## 6. `outputs/` — Kết quả do huấn luyện sinh ra (để xem/báo cáo, không phải để web đọc để chạy)

### `outputs/figures/hinh_confusion.png`
- **Vai trò**: minh họa ma trận nhầm lẫn của mô hình trên tập test.
- **Xuất ra**: ảnh PNG, heatmap 2x2 (thực tế x dự đoán).
- **Để làm gì**: dán vào báo cáo để giải thích mô hình nhầm bao nhiêu ca, nhầm theo chiều nào (bỏ sót khách không hài lòng hay báo động giả).

### `outputs/figures/hinh_importance.png`
- **Vai trò**: minh họa yếu tố nào ảnh hưởng mạnh nhất tới sự hài lòng.
- **Xuất ra**: ảnh PNG, biểu đồ cột ngang xếp hạng theo permutation importance.
- **Để làm gì**: dán vào báo cáo để trả lời câu hỏi "khách sạn/hãng bay nên cải thiện gì trước" — đồng thời đây cũng là nguồn cho `TOP_FEATURES` hiển thị trên web.

### `outputs/logs/ket_qua.txt`
- **Vai trò**: toàn bộ log console của lần chạy `train_model.py` gần nhất.
- **Xuất ra**: text log đầy đủ các bước (so sánh mô hình, ngưỡng, điểm đánh giá...).
- **Để làm gì**: trích số liệu chính xác vào báo cáo mà không cần chạy lại script và chụp màn hình console.

### `outputs/logs/sanity_check.csv`
- **Vai trò**: "đề kiểm tra" — 5 dòng mẫu kèm đáp án đúng (`expected_proba`, `expected_label`) tính ngay lúc train.
- **Xuất ra**: file CSV 5 dòng.
- **Để làm gì**: `tools/kiem_tra_web.py` gửi 5 dòng này lên web qua API, so kết quả web trả về với đáp án trong file này — xác nhận web và mô hình đồng bộ.

---

## 7. `tools/` — Công cụ kiểm tra, không phải một phần của web lúc chạy

### `tools/check_stack.py`
- **Vai trò**: chẩn đoán cấu hình/stack của toàn project (không bắt buộc để web chạy, chỉ để rà soát rủi ro).
- **Xuất ra**: báo cáo console — framework đang dùng, model nạp ở đâu (đúng cấp module hay sai trong hàm), có tiền xử lý tay ngoài Pipeline không, có bật `debug=True`/lộ secret không.
- **Để làm gì**: để phát hiện sớm các lỗi kiến trúc phổ biến (nạp model lại mỗi request làm web chậm; tiền xử lý tay làm kết quả web lệch mô hình) trước khi demo/nộp bài.

### `tools/kiem_tra_web.py`
- **Vai trò**: nghiệm thu quan trọng nhất — xác nhận web cho kết quả giống hệt lúc train. Cần `run.py` đang chạy ở cửa sổ khác.
- **Xuất ra**: console in từng dòng KHỚP/LỆCH và dòng tổng kết `x/5 dong khop`.
- **Để làm gì**: để chứng minh (chạy thật, không chỉ "chắc là ổn") rằng toàn bộ tiền xử lý nằm đúng trong Pipeline, không có bước nào bị làm khác đi ở phía web — đây là bước nghiệm thu bắt buộc trước khi báo cáo "web hoạt động đúng".

---

## 8. Các thư mục còn trống — dành cho phần làm tiếp

| Thư mục | Vai trò dự kiến | Xuất ra dự kiến | Để làm gì |
|---|---|---|---|
| `instance/` | Nơi lưu dữ liệu runtime, không phải mã nguồn | File SQLite (`.db`) | Lưu lịch sử dự đoán, tài khoản người dùng — không commit lên git |
| `tests/` | Kiểm thử tự động | Kết quả pass/fail khi chạy `pytest` | Tự động phát hiện lỗi khi sửa code, không phải test tay mỗi lần |
| `deploy/` | Cấu hình triển khai | Dockerfile, config server | Đưa web lên môi trường thật (không phải máy cá nhân) |
| `docs/de-cuong/` | Chứa đề cương đề tài | File `.docx`/`.pdf` (hiện chưa có file nào) | Nộp cho giảng viên theo yêu cầu đề cương |
| `docs/bao-cao/` | Chứa báo cáo chính | File báo cáo | Sản phẩm nộp cuối môn |
| `docs/hinh-anh/` | Chứa ảnh chụp màn hình web | Ảnh PNG/JPG chụp tay | Minh họa giao diện thật trong báo cáo (khác `outputs/figures/`, vốn là hình tự vẽ bằng script) |

---

## 9. Tra nhanh: muốn sửa gì thì sửa file nào

| Muốn làm gì | Sửa file nào |
|---|---|
| Đổi nhãn tiếng Việt của một cột/giá trị trên form | `app/predictor.py` → `LABELS`/`VALUE_LABELS` |
| Đổi giao diện (màu, khoảng cách, bố cục) | `app/static/css/style.css` |
| Đổi cấu trúc trang (thêm/bớt khối hiển thị) | `app/templates/index.html` |
| Thêm route/API mới | `app/routes.py` |
| Thêm/bớt cột đầu vào của mô hình | Sửa dữ liệu rồi chạy lại `ml/train_model.py` — **không sửa tay `model_meta.json`** |
| Đổi mô hình/cách tiền xử lý | `ml/train_model.py` (hàm `make_pre`, danh sách `MODELS`) |
| Kiểm tra dữ liệu mới trước khi train | `ml/check_data.py` |
| Xác nhận web khớp model | `tools/kiem_tra_web.py` (cần `run.py` đang chạy) |
| Rà soát rủi ro cấu hình/stack | `tools/check_stack.py` |
