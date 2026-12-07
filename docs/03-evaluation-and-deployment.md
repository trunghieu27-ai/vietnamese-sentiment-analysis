# 03. Đánh giá, trực quan hóa và triển khai

## 1. Đánh giá mô hình

Dùng cùng tập dữ liệu và cùng thứ tự nhãn `[0,1,2] = [Negative, Neutral, Positive]` cho tất cả mô hình.

| Chỉ số | Vai trò |
|---|---|
| **Macro-F1** | **Tiêu chí chính**: trung bình F1 của ba lớp, không thiên về lớp nhiều mẫu |
| **F1 / Recall Neutral** | Kiểm tra lớp ít mẫu có bị bỏ sót không |
| Accuracy | Tỷ lệ dự đoán chính xác tổng thể |
| Precision, Recall, F1 từng lớp | Phân tích đặc điểm lỗi từng nhãn |
| Confusion Matrix | Xác định nhầm Negative ↔ Neutral ↔ Positive |
| Inference latency | So sánh tốc độ trên cùng môi trường |

**Quy trình:** tuning trên train bằng CV, chọn model từ **validation**, khóa cấu hình từng ứng viên và mô hình thắng cuộc, đánh giá các ứng viên đã khóa trên **test** một lần. Không đổi mô hình thắng cuộc dựa trên test. Phân tích sai số qua câu phủ định, câu có nhiều sắc thái, câu ngắn/dài, câu bị nhầm Neutral.

Bảng báo cáo chờ số liệu thực nghiệm:

| Mô hình | Validation Macro-F1 | Test Accuracy | Test Macro-F1 | F1 Neutral |
|---|---|---|---|---|
| Naive Bayes | Chưa chạy | — | — | — |
| Logistic Regression | Chưa chạy | — | — | — |
| Linear SVM | Chưa chạy | — | — | — |

**Không điền kết quả giả định** hoặc sao chép metric từ bài báo thành kết quả của dự án.

## 2. Data Visualization và dashboard Streamlit

Thiết kế bốn trang chính:

| Trang | Biểu đồ / chức năng | Mục đích |
|---|---|---|
| **Dataset Overview** | Số mẫu theo split, phân bố sentiment, histogram độ dài, top từ khóa, heatmap `topic × sentiment` | Hiểu dữ liệu và mất cân bằng lớp |
| **TF-IDF Explorer** | Top word/bigram, heatmap TF-IDF trên mẫu nhỏ, Scatter 2D bằng `TruncatedSVD` | Giải thích biểu diễn văn bản |
| **Model Evaluation** | So sánh Accuracy/Macro-F1, F1 từng lớp, confusion matrix số lượng và chuẩn hóa, danh sách mẫu dự đoán sai | So sánh và giải thích hiệu quả |
| **Live Prediction** | Ô nhập bình luận, nhãn dự đoán, ví dụ thử, thông tin model/version | Demo hệ thống |

- **TruncatedSVD chỉ phục vụ trực quan hóa 2D**, không mặc định thay thế vector TF-IDF đầu vào của classifier.
- Phân biệt **Top mean TF-IDF** (thống kê đặc trưng) với **top coefficients** của Linear SVM/Logistic Regression (trọng số trong mô hình).
- Báo cáo rõ biểu đồ trên train/validation/test; không suy diễn chất lượng mô hình từ đồ thị 2D.
- Công cụ: pandas, Matplotlib/Seaborn, Plotly, Streamlit.

## 3. Inference và lưu mô hình

Lưu artifact đã huấn luyện:

```text
models/sentiment_pipeline.joblib   # TF-IDF + classifier trong sklearn.Pipeline
models/metadata.json               # label mapping, preprocess version, package versions, run ID
reports/metrics.csv                # kết quả thực nghiệm
reports/figures/                   # EDA và biểu đồ đánh giá
```

**Luồng inference:** nhận bình luận → kiểm tra không rỗng → tiền xử lý y như training → `pipeline.predict([text])` → ánh xạ nhãn → hiển thị.

Ví dụ logic tối thiểu:

```python
import joblib
from src.preprocessing import preprocess_text

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
model = joblib.load("models/sentiment_pipeline.joblib")

# preprocess_text phải được hiện thực và đồng bộ với train.
def predict(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Bình luận phải là chuỗi không rỗng")
    cleaned = preprocess_text(text)
    if not cleaned.strip():
        raise ValueError("Bình luận không được để trống")
    return LABELS[int(model.predict([cleaned])[0])]
```

**Quan trọng:** `LinearSVC.decision_function()` trả **decision score, không phải xác suất**. Không hiển thị phần trăm độ tin cậy nếu chưa có bước hiệu chỉnh xác suất phù hợp. Cần từ chối dự đoán khi thiếu model, input rỗng, hoặc artifact không tương thích; không tạo output giả. Chỉ nạp file `joblib` từ nguồn đáng tin cậy.

Metadata cần có `model_name`, `run_id`, `label_mapping`, `preprocessing_config`, `preprocessing_version`, `dataset_revision`, `python_version`, `package_versions`, `git_commit`, `config_hash` và validation metrics. Khi nạp, kiểm tra metadata và dùng đúng cấu hình tiền xử lý đã lưu; không lấy tùy chọn mới từ UI để thay đổi pipeline. Ví dụ trên chỉ áp dụng cho baseline preprocessing mặc định; triển khai thực tế phải truyền cấu hình đã lưu hoặc đóng gói preprocessing trong pipeline importable. Nếu dùng pipeline có preprocessing bên trong, không xử lý lần thứ hai.

## 4. Kiểm thử và triển khai

### 4.1. Pytest

| File | Tiêu chí kiểm thử |
|---|---|
| `test_data_loader.py` | Đúng schema, split, mapping nhãn, xử lý null/sai kiểu; phát hiện dữ liệu trùng |
| `test_preprocessing.py` | Unicode NFC, whitespace, lowercase; giữ dấu tiếng Việt và phủ định; kết quả ổn định |
| `test_pipeline.py` | Fit/predict cả 3 model với fixture nhỏ; TF-IDF không học token chỉ có ở validation/test; output chỉ có nhãn 0/1/2; lưu/nạp giữ kết quả |
| `test_predict.py` | Input rỗng/sai kiểu, câu hợp lệ, thiếu artifact, metadata không tương thích; SVM không được hiển thị score dưới dạng xác suất |

Unit test dùng fixture cục bộ, không bắt buộc Internet; kiểm thử tích hợp trên dataset thực chạy riêng. Các metric dùng `labels=[0,1,2]`, `zero_division=0`; kiểm tra thứ tự confusion matrix. Đo latency trên cùng CPU, warm-up và lặp lại; ghi median/p95 và số mẫu.

### 4.2. Cài đặt và chạy local

Các lệnh dưới đây là **giao diện CLI cần hiện thực** theo cấu trúc `src/` đã đặc tả; bộ docs chưa chứa code thực thi. Chạy từ root repository. Ví dụ Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.data_loader --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.visualization --config configs/config.yaml --stage eda
.\.venv\Scripts\python.exe -m src.train --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Trên Linux/macOS, tạo môi trường bằng `python3.11 -m venv .venv` và thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`. Sau khi kiểm tra thành công trên môi trường sạch, khóa phiên bản bằng `python -m pip freeze > requirements-lock.txt` (dùng Python trong venv); các lần tái lập cài từ lockfile tương thích nền tảng.

Streamlit đọc artifacts/báo cáo đã lưu, dùng `st.cache_resource` cho model, không train lại khi người dùng nhập bình luận. Nếu chưa có model hoặc report, hiển thị trạng thái chưa sẵn sàng. Docker là tùy chọn sau khi local hoạt động: dùng Python 3.11, dependency đã khóa, chạy non-root, expose cổng 8501; không bắt buộc GPU, API hoặc cơ sở dữ liệu riêng. Không mở dashboard ra Internet nếu chưa xem xét xác thực và quyền truy cập dữ liệu.

## 5. Kế hoạch và tiêu chí nghiệm thu

| Giai đoạn | Đầu ra |
|---|---|
| 1. Chuẩn bị và EDA | Dataset đúng split/schema, kiểm tra chất lượng, biểu đồ phân bố |
| 2. Train và thử nghiệm | 3 mô hình, so sánh n-gram/preprocessing, tuning CV trên train và chọn trên validation |
| 3. Đánh giá | Test Macro-F1, F1 Neutral, confusion matrix, error analysis |
| 4. Ứng dụng | Artifact có thể nạp lại, 4 trang dashboard Streamlit, dự đoán trực tiếp |

**Checklist:**

- [ ] Nhánh ML không dùng Deep Learning; tất cả đặc trưng đầu vào classifier ML là TF-IDF.
- [ ] Nhánh DL (PhoBERT, doc 04): chọn cấu hình trên validation, test chạy một lần; có `significance.json` so với Linear SVM; thiếu torch/Java/artifact thì app và CLI ML vẫn chạy.
- [ ] Không có data leakage: TF-IDF fit trên train; test chỉ dùng cho đánh giá cuối.
- [ ] Có báo cáo đầy đủ cả ba model, đặc biệt F1 Neutral.
- [ ] Pipeline và preprocessing tương thích giữa train và inference.
- [ ] Dashboard phân biệt số liệu thật với dữ liệu/giá trị minh họa.
- [ ] Mọi metric đều có log thực nghiệm, version và cấu hình để tái lập.
- [ ] Cài đặt thành công từ dependency lock trên môi trường CPU sạch; Pytest pass.
- [ ] CLI load → EDA → train → evaluate → Streamlit chạy được theo hướng dẫn.
- [ ] Chỉ bật tách từ tùy chọn sau khi xác minh không dùng neural network.

## 6. Tài liệu tham khảo chính

1. Nguyen et al. (2018), *UIT-VSFC: Vietnamese Students’ Feedback Corpus for Sentiment Analysis*: https://doi.org/10.1109/KSE.2018.8573337
2. UIT-NLP, dataset card: https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback
3. Pang, Lee & Vaithyanathan (2002), *Thumbs up? Sentiment Classification using Machine Learning Techniques*: https://aclanthology.org/W02-1011/
4. Joachims (1998), *Text Categorization with Support Vector Machines*: https://doi.org/10.1007/BFb0026683
5. Scikit-learn `TfidfVectorizer` / `Pipeline`: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
6. Streamlit documentation: https://docs.streamlit.io/
