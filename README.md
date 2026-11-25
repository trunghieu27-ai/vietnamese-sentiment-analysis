# Vietnamese Sentiment Analysis (UIT-VSFC)

Hệ thống phân loại cảm xúc phản hồi sinh viên tiếng Việt sử dụng **Machine Learning truyền thống** kết hợp biểu diễn đặc trưng **TF-IDF** (không sử dụng Deep Learning / neural network).

---

## 1. Mục tiêu và nhãn cảm xúc

Phân loại câu bình luận tiếng Việt (`sentence`) thành 3 nhãn cảm xúc (`sentiment`):

| ID | Nhãn | Ý nghĩa |
|---:|---|---|
| `0` | `Negative` | Tiêu cực |
| `1` | `Neutral` | Trung lập |
| `2` | `Positive` | Tích cực |

- **Bộ dữ liệu:** [UIT-VSFC (`uitnlp/vietnamese_students_feedback`)](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) gồm 3 tập chuẩn: Train (`11.426`), Validation (`1.583`), Test (`3.166`).
- **Tiêu chí lựa chọn mô hình:** Validation **Macro-F1** (kèm theo dõi **F1 Neutral** cho lớp thiểu số).

---

## 2. Kiến trúc hệ thống

### Luồng huấn luyện & đánh giá
1. **Tải và kiểm tra dữ liệu (`src/data_loader.py`):** Tải đúng revision từ `configs/config.yaml`, giữ nguyên split train/validation/test, kiểm tra schema, giá trị null và trùng lặp.
2. **Tiền xử lý nhất quán (`src/preprocessing.py`):** Chuẩn hóa Unicode `NFC`, chuẩn hóa khoảng trắng, chuyển chữ thường (giữ dấu tiếng Việt, phủ định và dấu câu cơ bản; tách từ tiếng Việt chỉ là tùy chọn thí nghiệm).
3. **Trích xuất đặc trưng (`src/feature_extraction.py`):** `TfidfVectorizer` (mặc định word unigram + bigram `(1, 2)`, giữ ma trận sparse CSR). Chỉ `fit` trên **train** (và trong từng fold CV của `sklearn.Pipeline`) để tránh data leakage.
4. **Huấn luyện & tinh chỉnh (`src/train.py`):** So sánh 3 mô hình trên cùng split và tiền xử lý:
   - `MultinomialNB`
   - `LogisticRegression`
   - `LinearSVC`
5. **Đánh giá & trực quan hóa (`src/evaluate.py`, `src/visualization.py`):** Đánh giá một lần trên tập test sau khi chốt mô hình từ validation; xuất metrics, confusion matrix, phân tích lỗi và biểu đồ EDA/TF-IDF.
6. **Dự đoán trực tiếp (`src/predict.py`) & Dashboard (`app/streamlit_app.py`):** Tải `models/sentiment_pipeline.joblib` và `models/metadata.json`, kiểm tra tương thích phiên bản tiền xử lý trước khi suy luận. Với `LinearSVC`, hệ thống chỉ hiển thị **decision score** (không giả lập xác suất `%`).

---

## 3. Cấu trúc thư mục

```text
.
├── app/
│   └── streamlit_app.py        # Dashboard Streamlit (4 trang & dự đoán trực tiếp)
├── configs/
│   └── config.yaml             # Cấu hình dataset, preprocessing, TF-IDF, CV & output
├── data/
│   ├── raw/                    # Snapshot dữ liệu theo split
│   └── processed/              # Dữ liệu sau xử lý (nếu xuất)
├── docs/
│   ├── 01-overview-and-architecture.md
│   ├── 02-data-and-training.md
│   └── 03-evaluation-and-deployment.md
├── models/
│   ├── sentiment_pipeline.joblib
│   └── metadata.json
├── reports/
│   ├── figures/                # Biểu đồ EDA và đánh giá
│   └── runs/                   # Log & kết quả từng run_id
├── src/
│   ├── data_loader.py          # Tải & kiểm tra chất lượng UIT-VSFC
│   ├── preprocessing.py        # Chuẩn hóa văn bản tiếng Việt (versioned)
│   ├── feature_extraction.py   # Cấu hình TfidfVectorizer
│   ├── visualization.py        # Biểu đồ EDA, TF-IDF 2D (TruncatedSVD), đánh giá
│   ├── train.py                # GridSearchCV trên train & chọn mô hình theo val Macro-F1
│   ├── evaluate.py             # Đánh giá trên test & error analysis
│   └── predict.py              # Module suy luận & CLI dự đoán bình luận
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_pipeline.py
│   └── test_predict.py
└── requirements.txt
```

---

## 4. Cài đặt môi trường

Yêu cầu **Python 3.11** (chạy hoàn toàn trên CPU).

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

---

## 5. Hướng dẫn sử dụng (CLI)

Chạy tất cả các lệnh từ thư mục gốc của repository (ví dụ dưới đây dùng Python trong `.venv` trên Windows PowerShell; trên Linux/macOS thay bằng `.venv/bin/python`).

### 5.1. Tải dữ liệu và sinh biểu đồ EDA

```powershell
.\.venv\Scripts\python.exe -m src.data_loader --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.visualization --config configs/config.yaml --stage eda
```

### 5.2. Huấn luyện và đánh giá mô hình

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
```

### 5.3. Dự đoán trực tiếp một bình luận

```powershell
.\.venv\Scripts\python.exe -m src.predict --text "Giảng viên dạy rất dễ hiểu và nhiệt tình!"
```

Tùy chọn đường dẫn artifact và định dạng JSON:

```powershell
.\.venv\Scripts\python.exe -m src.predict `
  --text "Phòng học hơi nóng nhưng thầy giảng khá ổn." `
  --model models/sentiment_pipeline.joblib `
  --metadata models/metadata.json `
  --json
```

### 5.4. Khởi chạy Dashboard Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 6. Kiểm thử tự động (Pytest)

Chạy toàn bộ unit test (dùng fixture cục bộ, không yêu cầu Internet):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Hoặc chạy riêng test pipeline và module dự đoán:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py tests/test_predict.py -v
```
