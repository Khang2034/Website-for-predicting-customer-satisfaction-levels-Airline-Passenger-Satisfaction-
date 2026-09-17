# Giải thích thuật ngữ trong README

Tài liệu này giải thích các thuật ngữ Machine Learning và kỹ thuật xuất hiện trong [README.md](README.md), theo đúng thứ tự chúng được nhắc đến.

## Dữ liệu và tiền xử lý

- **Dataset**: tập dữ liệu. Ở đây là *Airline Passenger Satisfaction* trên Kaggle, gồm `train.csv` (dữ liệu để huấn luyện) và `test.csv` (dữ liệu để đánh giá, mô hình chưa từng "nhìn thấy" khi huấn luyện).
- **Cột nhãn (target/label)**: cột chứa kết quả cần dự đoán. Ở đây là cột `satisfaction`, gồm 2 giá trị `satisfied` và `neutral or dissatisfied`.
- **Mất cân bằng lớp (class imbalance)**: khi một nhãn xuất hiện nhiều hơn hẳn nhãn còn lại (ví dụ 80% khách hài lòng, 20% không hài lòng). Nếu mất cân bằng, chỉ số `accuracy` dễ gây hiểu nhầm vì mô hình có thể đoán luôn "hài lòng" cho mọi người mà vẫn có accuracy cao.
- **Cột nên bỏ (ID-like / hằng số)**: cột chỉ mang tính định danh (ví dụ `id`, `Unnamed: 0`) hoặc chỉ có một giá trị duy nhất — không giúp mô hình học được gì, nên loại bỏ trước khi train.
- **Rò rỉ dữ liệu (data leakage)**: khi một cột dữ liệu vô tình chứa thông tin "từ tương lai" hoặc liên quan trực tiếp đến nhãn mà thực tế không có tại thời điểm cần dự đoán — khiến mô hình đạt điểm số cao giả tạo nhưng không dùng được thực tế. `check_data.py` phát hiện leakage bằng cách tính AUC của từng cột riêng lẻ với nhãn; nếu một cột đơn lẻ đã đoán đúng gần như tuyệt đối thì cần nghi ngờ.
- **PSI (Population Stability Index)**: chỉ số đo mức độ lệch phân phối dữ liệu giữa hai tập (ví dụ train và test). PSI càng cao nghĩa là dữ liệu hai tập càng khác nhau, đánh giá trên test có thể không phản ánh đúng thực tế.
- **Cột khảo sát (survey columns)**: các cột đánh giá dịch vụ theo thang điểm 0–5 (wifi, chỗ ngồi, đồ ăn...). Giá trị `0` ở đây thường có nghĩa là "không áp dụng" (ví dụ không dùng wifi) chứ không phải "tệ nhất", nên cần cân nhắc xử lý riêng.
- **Impute (điền khuyết)**: kỹ thuật điền giá trị cho các ô dữ liệu bị thiếu (NaN), ví dụ điền bằng trung vị (median) cho cột số hoặc giá trị xuất hiện nhiều nhất (most frequent) cho cột hạng mục.
- **One-Hot Encoding**: cách chuyển cột hạng mục (chữ, ví dụ `Class: Eco/Business/Eco Plus`) thành nhiều cột số 0/1, vì hầu hết mô hình ML chỉ hiểu số.
- **`handle_unknown='ignore'`**: tùy chọn của One-Hot Encoding để không bị lỗi khi gặp giá trị chưa từng thấy lúc huấn luyện (ví dụ khách nhập một hạng vé lạ trên web).
- **StandardScaler**: chuẩn hóa cột số về cùng thang đo (trung bình 0, độ lệch chuẩn 1), cần thiết cho các mô hình như Logistic Regression nhưng không cần cho Random Forest/HistGradientBoosting.

## Pipeline và mô hình

- **Pipeline (sklearn)**: một chuỗi các bước xử lý (điền khuyết → mã hóa → chuẩn hóa → mô hình) được gói lại thành một khối duy nhất. Lưu cả pipeline này (`model.joblib`) giúp phần web không cần viết lại các bước tiền xử lý, tránh sai lệch giữa lúc train và lúc dùng thực tế.
- **ColumnTransformer**: công cụ áp dụng các bước xử lý khác nhau cho từng nhóm cột (ví dụ xử lý cột số khác cột hạng mục) trong cùng một pipeline.
- **Logistic Regression**: mô hình phân loại tuyến tính đơn giản, dự đoán xác suất thuộc một lớp dựa trên tổ hợp tuyến tính của các đặc trưng đầu vào.
- **Random Forest**: mô hình gồm nhiều cây quyết định (decision tree) được huấn luyện trên các tập con dữ liệu khác nhau, kết quả cuối là trung bình/đa số phiếu của các cây.
- **HistGradientBoosting**: một biến thể của Gradient Boosting (xây cây quyết định tuần tự, cây sau sửa lỗi cây trước) được tối ưu tốc độ bằng cách gom giá trị số vào các "bin" (histogram). Đây là mô hình cho kết quả tốt nhất trong đồ án.
- **Cross-validation (kiểm định chéo, viết tắt CV)**: chia dữ liệu train thành nhiều phần (ví dụ 3 "fold"), lần lượt dùng một phần để kiểm tra và các phần còn lại để huấn luyện, rồi lấy trung bình kết quả. Giúp đánh giá mô hình đáng tin cậy hơn so với chỉ chia train/test một lần.
- **StratifiedKFold**: một cách chia fold cho cross-validation sao cho tỉ lệ các lớp (hài lòng/không hài lòng) ở mỗi fold gần giống tỉ lệ gốc, tránh chia lệch lớp.

## Ngưỡng quyết định và đánh giá mô hình

- **Xác suất dự đoán (predicted probability / `predict_proba`)**: mô hình phân loại không chỉ trả về nhãn mà còn trả về xác suất (0–1) cho từng lớp.
- **Ngưỡng quyết định (threshold)**: mức xác suất dùng để quyết định gán nhãn nào. Mặc định thường là 0.5 (xác suất ≥ 0.5 thì gán lớp dương), nhưng có thể chọn ngưỡng khác để tối ưu một chỉ số cụ thể (ở đây là F1).
- **Confusion matrix (ma trận nhầm lẫn)**: bảng 2x2 (với bài toán 2 lớp) thể hiện số lượng dự đoán đúng/sai theo từng lớp thực tế, gồm 4 ô: dự đoán đúng lớp dương, dự đoán đúng lớp âm, dự đoán nhầm lớp dương thành âm, và ngược lại.
- **Precision (độ chính xác)**: trong số các trường hợp mô hình dự đoán là lớp dương (ví dụ "không hài lòng"), bao nhiêu phần trăm là đúng thực sự.
- **Recall (độ bao phủ/độ nhạy)**: trong số các trường hợp thực sự thuộc lớp dương, mô hình phát hiện đúng được bao nhiêu phần trăm. Đây là chỉ số quan trọng nhất trong đồ án vì bỏ sót khách không hài lòng sẽ tốn kém hơn.
- **F1-score**: trung bình điều hòa (harmonic mean) của Precision và Recall, dùng khi muốn cân bằng cả hai chỉ số thay vì chỉ nhìn một cái.
- **Accuracy (độ chính xác tổng thể)**: tỉ lệ dự đoán đúng trên tổng số mẫu. Dễ gây hiểu nhầm khi dữ liệu mất cân bằng lớp (xem "baseline accuracy" bên dưới).
- **Baseline accuracy (mốc đoán hết 1 lớp)**: accuracy nếu mô hình luôn đoán một lớp duy nhất (lớp chiếm đa số). Mô hình thực sự "học được gì" thì accuracy phải cao hơn hẳn mốc này.
- **ROC-AUC**: diện tích dưới đường cong ROC (Receiver Operating Characteristic), đo khả năng mô hình phân biệt hai lớp ở mọi ngưỡng quyết định. Giá trị từ 0.5 (đoán ngẫu nhiên) đến 1.0 (phân biệt hoàn hảo).
- **PR-AUC / Average Precision (AP)**: diện tích dưới đường cong Precision-Recall, thường được dùng thay ROC-AUC khi dữ liệu mất cân bằng lớp mạnh vì nó nhạy hơn với lớp thiểu số.
- **Precision-Recall curve**: đường biểu diễn sự đánh đổi giữa Precision và Recall khi thay đổi ngưỡng quyết định; dùng để chọn ngưỡng tối ưu F1 trong `train_model.py`.

## Diễn giải mô hình

- **Permutation importance (độ quan trọng theo hoán vị)**: cách đo mức độ quan trọng của một cột dữ liệu bằng cách xáo trộn ngẫu nhiên giá trị cột đó rồi xem điểm số mô hình (ROC-AUC) giảm bao nhiêu. Giảm càng nhiều thì cột đó càng quan trọng.
- **`feature_order`**: thứ tự các cột đầu vào mà mô hình yêu cầu. Khi dự đoán (kể cả trên web), dữ liệu đầu vào phải được sắp xếp/đặt tên đúng theo thứ tự này để tránh sai lệch.

## Khác

- **`model.joblib`**: file lưu lại toàn bộ pipeline (tiền xử lý + mô hình) đã huấn luyện, dùng thư viện `joblib` để lưu/nạp nhanh các đối tượng Python (đặc biệt là mô hình scikit-learn).
- **`model_meta.json`**: file mô tả thông tin đi kèm mô hình (tên cột, giá trị hợp lệ, khoảng giá trị số, ngưỡng quyết định, chỉ số đánh giá) để phần web dùng sinh form nhập liệu và diễn giải kết quả mà không cần đọc lại dữ liệu gốc.
- **Sanity check (kiểm tra đối chiếu)**: bước lấy vài dòng dữ liệu mẫu, tính sẵn kết quả dự đoán mong đợi (`sanity_check.csv`), sau đó so sánh với kết quả mà website trả về để đảm bảo web và script huấn luyện cho ra cùng một kết quả.
- **Flask**: một framework (thư viện) viết ứng dụng web bằng Python, được đề xuất dùng để xây `server.py` vì đồ án có sẵn thư mục `templates/` (chứa HTML) và `static/` (chứa CSS/JS) — đúng cấu trúc chuẩn của Flask.
