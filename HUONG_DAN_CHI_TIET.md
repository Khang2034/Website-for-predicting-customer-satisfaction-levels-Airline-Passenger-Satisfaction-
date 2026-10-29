# Hướng dẫn chi tiết cách hoạt động của từng file

Mỗi file dưới đây được mô tả theo 3 ý: **Vai trò** (nó làm gì), **Xuất ra** (nó tạo ra cái gì — file, response HTTP, biến, log...), **Để làm gì** (cái xuất ra đó được ai/cái gì dùng tiếp, và dùng vào việc gì).

Giải thích thuật ngữ ML xem ở [THUAT_NGU.md](THUAT_NGU.md). Tổng quan đề tài và lệnh chạy nhanh xem ở [README.md](README.md).

> **Thay đổi so với bản trước:** phần web đã gộp `app/routes.py` + `app/predictor.py` thành một file `app/server.py`; thêm `app/database.py` (lưu lịch sử dự đoán bằng SQLite) và trang `/lich-su`; CSS chuyển từ `app/static/css/style.css` sang `app/static/style.css`; thêm `ml/eda.py` (phân tích khám phá dữ liệu). Các file cũ được giữ lại làm bản sao lưu trong `app/_cu/`.

---

## 0. Sơ đồ tổng thể — ai xuất ra cái gì cho ai

```
data/raw/*.csv ──> ml/check_data.py ──> cảnh báo (console) ──> người đọc, quyết định có train không
data/raw/train.csv ──> ml/eda.py ──> outputs/figures/eda_*.png + outputs/logs/nhan_xet_eda.txt ──> báo cáo
data/raw/*.csv ──> ml/train_model.py ──> models/*, outputs/* ──> app/server.py đọc lại + báo cáo dùng hình/log

run.py ──> app/server.py ──> models/* (đọc 1 lần lúc khởi động)
                 │    └───> app/database.py ──> instance/app.db (ghi mỗi lần dự đoán, đọc cho /lich-su)
                 ▼
   HTML (app/templates/index.html, app/templates/lich_su.html + app/static/style.css)
   hoặc JSON (/api/predict, /health)
                 │
                 ▼
          trình duyệt / tools/kiem_tra_web.py
```

---

## 1. Thư mục gốc

### `run.py`
- **Vai trò**: điểm khởi chạy web duy nhất. Chỉ import `app` từ `app/server.py` rồi chạy.
- **Xuất ra**: một server HTTP sống tại `http://127.0.0.1:5000` (gọi `app.run(host="127.0.0.1", port=5000, debug=False)`).
- **Để làm gì**: để người dùng mở trình duyệt vào địa chỉ đó, và để `tools/kiem_tra_web.py` có một server thật để gửi request HTTP tới.

### `requirements.txt`
- **Vai trò**: khai báo đúng thư viện + đúng phiên bản Python cần để project chạy được.
- **Xuất ra**: không xuất runtime gì, chỉ là file cấu hình tĩnh.
- **Để làm gì**: để `pip install -r requirements.txt` cài đủ môi trường trên máy khác (hoặc khi nộp bài), tránh thiếu thư viện hoặc lệch phiên bản gây lỗi. (SQLite dùng `sqlite3` có sẵn trong Python, không cần thêm thư viện.)

### `.gitignore`
- **Vai trò**: khai báo file/thư mục không nên đưa vào git.
- **Xuất ra**: không xuất gì, chỉ ảnh hưởng hành vi của `git add`/`git status`.
- **Để làm gì**: để không commit nhầm cache Python, môi trường ảo, file `.env` chứa bí mật, hoặc file `instance/*.db` (lịch sử dự đoán sinh lúc chạy).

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
- **Vai trò**: chỉ đánh dấu `app/` là một package Python (chứa một dòng docstring). Không còn hàm `create_app()`.
- **Xuất ra**: không có gì.
- **Để làm gì**: để `run.py` viết được `from app.server import app` và `server.py` viết được `from app import database`.

### `app/server.py`
- **Vai trò**: toàn bộ ứng dụng web Flask trong một file — nạp mô hình, sinh form, kiểm tra dữ liệu nhập, dự đoán, ghi lịch sử, định nghĩa route. Phần nạp mô hình chạy **1 lần khi import**, không chạy lại mỗi request.
- **Xuất ra**:
  - Biến cấp module: `app` (đối tượng Flask, giới hạn upload 2 MB), `MODEL`, `META` (nạp từ `models/model.joblib` và `models/model_meta.json`), `THRESHOLD`, `TOP_FEATURES`, `FIELDS` (mô tả 22 ô nhập).
  - Nhãn tiếng Việt: `LABELS` (tên cột), `VALUE_LABELS` (giá trị phân loại), `SURVEY_OPTIONS` (thang 0–5, với 0 = "không áp dụng"), `HARD_LIMITS` (giới hạn hợp lý cho cột số).
  - Hàm `parse_input(src)` → `(row, errors)`; `predict(row)` → `(xác suất, nhãn)`; `suggestions(row)` → tối đa 5 gợi ý cải thiện.
  - Route:
    - `GET/POST /` → trang HTML dự đoán (render `index.html`); khi dự đoán thành công thì ghi 1 dòng lịch sử với `source="web"`.
    - `POST /api/predict` → JSON `{"probability_dissatisfied", "label", "threshold"}` hoặc lỗi 400; ghi lịch sử với `source="api"`.
    - `GET /lich-su` → trang lịch sử (render `lich_su.html`), nhận tham số `?page=` và `?nhan=` (lọc theo nhãn).
    - `GET /health` → JSON `{"status", "model", "sklearn"}`.
    - Lỗi 413/500 → JSON lỗi gọn, không lộ stack trace.
- **Để làm gì**:
  - `FIELDS` → truyền cho `index.html` để vẽ form tự động, không cần sửa HTML khi đổi cột.
  - `parse_input`/`predict` được dùng chung cho cả `/` (form) và `/api/predict` (JSON), đảm bảo 2 đường vào chạy đúng một logic.
  - Nếu ghi lịch sử bị lỗi, chỉ ghi cảnh báo vào log — kết quả dự đoán vẫn trả về bình thường.
  - Nếu thiếu `models/model.joblib` hoặc `model_meta.json`, server dừng ngay với thông báo "chạy `python ml/train_model.py` trước".

### `app/database.py`
- **Vai trò**: lưu và đọc lịch sử dự đoán bằng SQLite (thư viện `sqlite3` có sẵn).
- **Xuất ra**:
  - File `instance/app.db` (tự tạo thư mục nếu chưa có) với 2 bảng:
    - `predictions` — mỗi lần dự đoán một dòng: thời gian (giờ Việt Nam), nguồn `web`/`api`, dữ liệu nhập (JSON), xác suất, nhãn, ngưỡng, tên mô hình, `user_id`.
    - `users` — tài khoản (tạo sẵn bảng, **chưa dùng**, chuẩn bị cho phần đăng nhập).
  - Hàm: `init_db()`, `save_prediction(...)` → id bản ghi, `get_predictions(page, label, source)` → `(danh_sach, tong_so)` (20 dòng/trang), `get_prediction(id)`, `summary()` (tổng số, đếm theo nhãn/nguồn/ngày, xác suất trung bình), `xoa_het()`.
- **Để làm gì**: `server.py` gọi `init_db()` lúc khởi động, `save_prediction` sau mỗi lần dự đoán, `get_predictions` + `summary` cho trang `/lich-su`. Chạy riêng `python -m app.database` để tạo database và in số bản ghi hiện có. `xoa_het()` dùng khi muốn xóa dữ liệu thử nghiệm.

### `app/templates/index.html`
- **Vai trò**: trang nhập liệu và hiển thị kết quả (Jinja2 template).
- **Xuất ra**: mã HTML gửi về trình duyệt — form 22 ô (ô "ảnh hưởng mạnh" được đánh dấu), khối kết quả (% xác suất, thanh đo có vạch ngưỡng, gợi ý cải thiện), khối "Về mô hình" (accuracy, recall, ROC-AUC, mốc đoán bừa), và liên kết sang trang lịch sử.
- **Để làm gì**: để người dùng nhập, bấm "Dự đoán" và thấy kết quả ngay trên trang, không cần gọi API tay.

### `app/templates/lich_su.html`
- **Vai trò**: trang xem lịch sử dự đoán (Jinja2 template).
- **Xuất ra**: HTML gồm khối tổng quan (tổng số lần, số dự đoán hài lòng/không hài lòng, xác suất trung bình, số lần qua web/API), nút lọc (Tất cả / Không hài lòng / Hài lòng), bảng danh sách (thời gian, kết quả, xác suất kèm thanh nhỏ, hạng vé, mục đích, tuổi, nguồn) và phân trang.
- **Để làm gì**: để xem lại các lần dự đoán đã làm, minh họa tính năng lưu trữ trong báo cáo/demo.

### `app/static/style.css`
- **Vai trò**: định dạng giao diện cho cả 2 trang (màu, bố cục, bảng, nút lọc, phân trang, responsive).
- **Xuất ra**: file CSS được trình duyệt tải về qua `/static/style.css`.
- **Để làm gì**: tạo giao diện có màu sắc, thẻ kết quả đổi màu theo cảnh báo/ổn, thanh đo trực quan, bảng lịch sử dễ đọc.

### `app/_cu/` *(bản sao lưu, không dùng khi chạy)*
- **Vai trò**: chứa phiên bản web cũ trước khi gộp: `__init__.py.bak`, `routes.py.bak`, `predictor.py.bak`, `index.html.bak`, `style.css.bak`.
- **Xuất ra**: không có gì — đuôi `.bak` nên Python/Flask không nạp.
- **Để làm gì**: để đối chiếu hoặc khôi phục khi cần. Có thể xóa khi đã chắc phiên bản mới ổn.

### `app/auth/` *(trống, có `.gitkeep`)*
- **Vai trò**: chỗ dành cho đăng nhập/phân quyền (chưa làm).
- **Xuất ra**: hiện tại không có gì.
- **Để làm gì**: dự kiến chứa logic xác thực user (dùng bảng `users` đã có trong `app/database.py`), chặn các route `/`, `/api/predict`, `/lich-su`.

---

## 3. `ml/` — Phân tích và huấn luyện (chạy tay, không chạy khi web khởi động)

### `ml/check_data.py`
- **Vai trò**: rà soát dữ liệu trước khi train — chỉ đọc, không sửa file nào.
- **Xuất ra**: log cảnh báo in ra console (ví dụ: "Nhãn mất cân bằng", "Cột X nghi leakage", "PSI lệch 0.3").
- **Để làm gì**: để biết nên bỏ cột nào, có cần xử lý mất cân bằng lớp không, có rò rỉ dữ liệu không — **trước khi** tốn thời gian train.

### `ml/eda.py`
- **Vai trò**: phân tích khám phá dữ liệu (EDA) trên `data/raw/train.csv` — vẽ biểu đồ và tự viết nhận xét kèm số liệu thật. Chạy: `python ml/eda.py`.
- **Xuất ra** (8 file):
  - `outputs/figures/eda_1_phan_bo_nhan.png` — phân bố nhãn.
  - `outputs/figures/eda_2_ty_le_theo_nhom.png` — tỷ lệ không hài lòng theo hạng vé, mục đích chuyến bay, loại khách.
  - `outputs/figures/eda_3_diem_tung_hang_muc.png` — điểm trung bình từng hạng mục dịch vụ của 2 nhóm.
  - `outputs/figures/eda_4_theo_do_tuoi.png` — tỷ lệ không hài lòng theo nhóm tuổi.
  - `outputs/figures/eda_5_tuong_quan.png` — ma trận tương quan giữa các hạng mục.
  - `outputs/figures/eda_6_tre_gio.png` — tỷ lệ không hài lòng theo số phút trễ.
  - `outputs/figures/eda_7_gia_tri_khong.png` — tỷ lệ giá trị 0 ("không áp dụng") ở từng hạng mục.
  - `outputs/logs/nhan_xet_eda.txt` — các nhận xét đánh số, có số liệu cụ thể (cũng in ra console).
- **Để làm gì**: dán hình và trích nhận xét vào chương "Phân tích dữ liệu" của báo cáo. Nếu đã có `models/model_meta.json`, script còn đối chiếu các hạng mục chênh lệch lớn nhất với độ quan trọng thực tế của mô hình — nên chạy **sau** `train_model.py` để có thêm nhận xét này.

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
  - `model.joblib` → `app/server.py` nạp để dự đoán thật trên web.
  - `model_meta.json` → `app/server.py` dùng sinh form, validate, lấy ngưỡng quyết định; `ml/eda.py` dùng để đối chiếu độ quan trọng.
  - `hinh_confusion.png`, `hinh_importance.png` → dán vào báo cáo (`docs/bao-cao/`) để minh họa kết quả.
  - `sanity_check.csv` → `tools/kiem_tra_web.py` dùng làm "đáp án" đối chiếu với web.
  - `ket_qua.txt` → trích số liệu (ROC-AUC, accuracy, bảng so sánh mô hình...) vào báo cáo mà không cần chạy lại script.

### `ml/eda/` *(trống, có `.gitkeep`)*
- **Vai trò**: thư mục dự kiến cho EDA từ trước; hiện EDA đã nằm ở file `ml/eda.py`.
- **Xuất ra**: không có gì.
- **Để làm gì**: có thể dùng chứa notebook phân tích thêm, hoặc xóa đi cho gọn.

---

## 4. `models/` — Mô hình đã huấn luyện (do `ml/train_model.py` sinh ra)

### `models/model.joblib`
- **Vai trò**: lưu lại toàn bộ Pipeline đã huấn luyện (tiền xử lý + mô hình HistGradientBoosting) dưới dạng file nhị phân.
- **Xuất ra**: khi nạp lại (`joblib.load`), trả về một object Pipeline có thể gọi `.predict_proba(df)` ngay.
- **Để làm gì**: để `app/server.py` dự đoán mà không cần huấn luyện lại — huấn luyện 1 lần, dùng lại mãi cho tới khi train lại.

### `models/model_meta.json`
- **Vai trò**: mô tả "hợp đồng" giữa mô hình và web — tên cột, giá trị hợp lệ, ngưỡng, điểm đánh giá.
- **Xuất ra**: dict JSON với các khóa `feature_order`, `numeric_columns`, `categorical_columns`, `survey_columns`, `categorical_choices`, `numeric_ranges`, `threshold`, `positive_class`, `negative_class`, `metrics_on_test`, `top_features`, `model`, `sklearn_version`...
- **Để làm gì**: để `app/server.py` sinh form đúng, validate input đúng, dự đoán đúng thứ tự cột, và hiển thị điểm đánh giá mô hình trên trang — tất cả tự động theo dữ liệu thật, không viết cứng trong code web.

---

## 5. `data/` — Dữ liệu

### `data/raw/train.csv`, `data/raw/test.csv`
- **Vai trò**: dữ liệu gốc từ Kaggle (*Airline Passenger Satisfaction*), chưa qua xử lý.
- **Xuất ra**: 103.904 dòng (train) + 25.976 dòng (test), mỗi dòng là một khách hàng với các cột đánh giá dịch vụ.
- **Để làm gì**: `train.csv` để `ml/train_model.py` học mô hình và `ml/eda.py` phân tích; `test.csv` để đánh giá mô hình trên dữ liệu nó chưa từng thấy.

### `data/processed/` *(trống, có `.gitkeep`)*
- **Vai trò**: chỗ dành cho dữ liệu đã qua làm sạch/xử lý.
- **Xuất ra**: hiện tại không có gì.
- **Để làm gì**: dự kiến chứa dữ liệu người dùng tải lên (tính năng "dự đoán hàng loạt từ CSV") sau khi đã làm sạch, hoặc cache một bước xử lý nặng.

---

## 6. `outputs/` — Kết quả sinh ra (để xem/báo cáo, web không đọc)

### `outputs/figures/hinh_confusion.png` *(từ `train_model.py`)*
- **Vai trò**: minh họa ma trận nhầm lẫn của mô hình trên tập test.
- **Xuất ra**: ảnh PNG, heatmap 2x2 (thực tế x dự đoán).
- **Để làm gì**: giải thích trong báo cáo mô hình nhầm bao nhiêu ca, nhầm theo chiều nào (bỏ sót khách không hài lòng hay báo động giả).

### `outputs/figures/hinh_importance.png` *(từ `train_model.py`)*
- **Vai trò**: minh họa yếu tố nào ảnh hưởng mạnh nhất tới sự hài lòng.
- **Xuất ra**: ảnh PNG, biểu đồ cột ngang xếp hạng theo permutation importance.
- **Để làm gì**: trả lời câu hỏi "hãng bay nên cải thiện gì trước" — cùng nguồn với `top_features` mà web dùng để đánh dấu ô "ảnh hưởng mạnh" và đưa ra gợi ý.

### `outputs/figures/eda_1_...png` → `eda_7_...png` *(từ `ml/eda.py`)*
- **Vai trò**: 7 biểu đồ mô tả dữ liệu (xem danh sách ở mục `ml/eda.py`).
- **Xuất ra**: ảnh PNG, dùng chung một bảng màu.
- **Để làm gì**: dán vào phần phân tích dữ liệu của báo cáo, trước phần huấn luyện.

### `outputs/logs/ket_qua.txt` *(từ `train_model.py`)*
- **Vai trò**: toàn bộ log console của lần chạy `train_model.py` gần nhất.
- **Xuất ra**: text log đầy đủ các bước (so sánh mô hình, ngưỡng, điểm đánh giá...).
- **Để làm gì**: trích số liệu chính xác vào báo cáo mà không cần chạy lại script.

### `outputs/logs/nhan_xet_eda.txt` *(từ `ml/eda.py`)*
- **Vai trò**: các nhận xét rút ra từ EDA, kèm số liệu thật.
- **Xuất ra**: file text tiếng Việt, mỗi nhận xét một mục đánh số.
- **Để làm gì**: làm khung nội dung cho chương phân tích dữ liệu trong báo cáo.

### `outputs/logs/sanity_check.csv` *(từ `train_model.py`)*
- **Vai trò**: "đề kiểm tra" — 5 dòng mẫu kèm đáp án đúng (`expected_proba`, `expected_label`) tính ngay lúc train.
- **Xuất ra**: file CSV 5 dòng.
- **Để làm gì**: `tools/kiem_tra_web.py` gửi 5 dòng này lên web qua API, so kết quả web trả về với đáp án — xác nhận web và mô hình đồng bộ.

---

## 7. `instance/` — Dữ liệu sinh lúc chạy web

### `instance/app.db`
- **Vai trò**: database SQLite chứa lịch sử dự đoán (và bảng `users` chưa dùng).
- **Xuất ra**: do `app/database.py` tự tạo lần đầu chạy web; mỗi lần dự đoán thêm một dòng.
- **Để làm gì**: là nguồn dữ liệu cho trang `/lich-su`. **Không commit lên git** (đã có trong `.gitignore`). Xóa file này (khi server đã tắt) là cách nhanh nhất để làm sạch lịch sử — lần chạy sau sẽ tạo lại file trống.
- **Lưu ý**: `tools/kiem_tra_web.py` gọi `/api/predict` nên mỗi lần chạy sẽ thêm 5 dòng `source="api"` vào lịch sử.

---

## 8. `tools/` — Công cụ kiểm tra, không phải một phần của web lúc chạy

### `tools/check_stack.py`
- **Vai trò**: chẩn đoán cấu hình/stack của toàn project (không bắt buộc để web chạy, chỉ để rà soát rủi ro).
- **Xuất ra**: báo cáo console — framework đang dùng, model nạp ở đâu (đúng cấp module hay sai trong hàm), có tiền xử lý tay ngoài Pipeline không, có bật `debug=True`/lộ secret không.
- **Để làm gì**: phát hiện sớm các lỗi kiến trúc phổ biến (nạp model lại mỗi request làm web chậm; tiền xử lý tay làm kết quả web lệch mô hình) trước khi demo/nộp bài.

### `tools/kiem_tra_web.py`
- **Vai trò**: nghiệm thu quan trọng nhất — xác nhận web cho kết quả giống hệt lúc train. Cần web đang chạy ở cửa sổ khác bằng `python run.py` (lời nhắc trong file vẫn ghi `python server.py` theo tên cũ — lệnh đúng hiện nay là `python run.py`).
- **Xuất ra**: console in từng dòng KHỚP/LỆCH và dòng tổng kết `x/5 dong khop`.
- **Để làm gì**: chứng minh bằng chạy thật rằng toàn bộ tiền xử lý nằm đúng trong Pipeline, không có bước nào bị làm khác đi ở phía web — bước nghiệm thu bắt buộc trước khi báo cáo "web hoạt động đúng".

---

## 9. Các thư mục còn trống — dành cho phần làm tiếp

| Thư mục | Vai trò dự kiến | Xuất ra dự kiến | Để làm gì |
|---|---|---|---|
| `app/auth/` | Đăng nhập/phân quyền | Route đăng nhập, decorator chặn truy cập | Dùng bảng `users` đã có trong `instance/app.db` |
| `tests/` | Kiểm thử tự động | Kết quả pass/fail khi chạy `pytest` | Dùng `from app.server import app` rồi `app.test_client()` để test route mà không cần mở cổng mạng |
| `deploy/` | Cấu hình triển khai | Dockerfile, config server | Đưa web lên môi trường thật (không phải máy cá nhân) |
| `docs/de-cuong/` | Chứa đề cương đề tài | File `.docx`/`.pdf` | Nộp cho giảng viên theo yêu cầu đề cương |
| `docs/bao-cao/` | Chứa báo cáo chính | File báo cáo | Sản phẩm nộp cuối môn |
| `docs/hinh-anh/` | Chứa ảnh chụp màn hình web | Ảnh PNG/JPG chụp tay | Minh họa giao diện thật (trang dự đoán, trang lịch sử) — khác `outputs/figures/`, vốn là hình vẽ bằng script |

---

## 10. Thứ tự chạy đề xuất

```
pip install -r requirements.txt
python ml/check_data.py        # 1. rà soát dữ liệu
python ml/train_model.py       # 2. huấn luyện -> models/*, outputs/*
python ml/eda.py               # 3. biểu đồ + nhận xét EDA (chạy sau bước 2 để có đối chiếu với mô hình)
python run.py                  # 4. mở http://127.0.0.1:5000  (lịch sử: /lich-su)
python tools/kiem_tra_web.py   # 5. ở cửa sổ khác, khi run.py đang chạy
```

---

## 11. Tra nhanh: muốn sửa gì thì sửa file nào

| Muốn làm gì | Sửa file nào |
|---|---|
| Đổi nhãn tiếng Việt của một cột/giá trị trên form | `app/server.py` → `LABELS`/`VALUE_LABELS` |
| Đổi giới hạn hợp lệ của cột số (tuổi, quãng đường, phút trễ) | `app/server.py` → `HARD_LIMITS` |
| Đổi giao diện (màu, khoảng cách, bố cục) | `app/static/style.css` |
| Đổi cấu trúc trang dự đoán | `app/templates/index.html` |
| Đổi cấu trúc trang lịch sử (cột bảng, bộ lọc) | `app/templates/lich_su.html` (+ route `lich_su` trong `app/server.py`) |
| Thêm route/API mới | `app/server.py` |
| Đổi số dòng mỗi trang lịch sử | `app/database.py` → `PAGE_SIZE` |
| Thêm cột vào bảng lịch sử / đổi schema | `app/database.py` → `SCHEMA` (database cũ không tự thêm cột — cần xóa `instance/app.db` hoặc `ALTER TABLE`) |
| Xóa toàn bộ lịch sử | Tắt server rồi xóa `instance/app.db`, hoặc gọi `database.xoa_het()` |
| Thêm/bớt cột đầu vào của mô hình | Sửa dữ liệu rồi chạy lại `ml/train_model.py` — **không sửa tay `model_meta.json`** |
| Đổi mô hình/cách tiền xử lý | `ml/train_model.py` (hàm `make_pre`, danh sách `MODELS`) |
| Thêm/sửa biểu đồ EDA | `ml/eda.py` |
| Kiểm tra dữ liệu mới trước khi train | `ml/check_data.py` |
| Xác nhận web khớp model | `tools/kiem_tra_web.py` (cần `run.py` đang chạy) |
| Rà soát rủi ro cấu hình/stack | `tools/check_stack.py` |
