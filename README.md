# Vietnamese Sentiment Analysis (UIT-VSFC)

Hệ thống phân loại cảm xúc phản hồi sinh viên tiếng Việt gồm hai nhánh:

- **Baseline — Machine Learning truyền thống** + đặc trưng **TF-IDF** (NB / LR / Linear SVM), chạy hoàn toàn trên CPU.
- **Mở rộng — Deep Learning**: fine-tune **PhoBERT-base-v2** với tách từ **VnCoreNLP** (tùy chọn; xem [docs/04](docs/04-deep-learning-phobert.md)).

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

## 5b. Nhánh Deep Learning — PhoBERT (tùy chọn)

Đặc tả đầy đủ: [docs/04-deep-learning-phobert.md](docs/04-deep-learning-phobert.md). Cần GPU NVIDIA (đã thử trên RTX 4060 8GB) để huấn luyện; suy luận chạy được trên CPU.

### Cài đặt

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-dl.txt
```

- Cần **Java ≥ 8** trên `PATH` (VnCoreNLP). Nếu chưa đặt `JAVA_HOME`, hệ thống tự dò từ `java`.
- Tải VnCoreNLP (chỉ cần bộ tách từ) vào `models/vncorenlp/`. `py_vncorenlp.download_model` cần `wget`, nên trên Windows tải thủ công:

```powershell
$B = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master"
New-Item -ItemType Directory -Force models/vncorenlp/models/wordsegmenter | Out-Null
curl.exe -L -o models/vncorenlp/VnCoreNLP-1.2.jar "$B/VnCoreNLP-1.2.jar"
curl.exe -L -o models/vncorenlp/models/wordsegmenter/vi-vocab "$B/models/wordsegmenter/vi-vocab"
curl.exe -L -o models/vncorenlp/models/wordsegmenter/wordsegmenter.rdr "$B/models/wordsegmenter/wordsegmenter.rdr"
```

### Huấn luyện, đánh giá, dự đoán

```powershell
# DL01 (CE thường) + DL02 (CE class_weight=balanced), mỗi cấu hình 3 seed
.\.venv\Scripts\python.exe -m src.dl.train_transformer --config configs/config.yaml
# Đánh giá 4 mô hình (NB/LR/SVM + PhoBERT) + paired bootstrap PhoBERT vs SVM
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
# Dự đoán bằng PhoBERT: truyền thư mục mô hình
.\.venv\Scripts\python.exe -m src.predict --model models/phobert --text "Phòng học hơi nóng nhưng thầy giảng khá ổn." --json
```

Dashboard tự phát hiện `models/phobert/` và cho chọn PhoBERT / Linear SVM; thiếu torch, Java hoặc artifact thì dùng Linear SVM.

### Kết quả (mô hình hiện tại: run `run_20261207_161246_dl`, train có bổ sung câu khen phủ định; số liệu từ `reports/metrics.csv`)

| Mô hình | Val Macro-F1 | Test Macro-F1 | Test Accuracy | Test F1 Neutral | Latency (ms/câu, batch) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.696 | 0.647 | 0.863 | 0.170 | 0.013 (CPU) |
| Logistic Regression | 0.764 | 0.731 | 0.886 | 0.363 | 0.013 (CPU) |
| Linear SVM | 0.775 | 0.729 | 0.892 | 0.354 | 0.013 (CPU) |
| **PhoBERT-base-v2** (DL01, seed 44, v2) | **0.883** | **0.841** | **0.944** | **0.602** | 1.53 (CUDA) |

- Paired bootstrap trên test (1000 lần lấy mẫu): Macro-F1 PhoBERT − Linear SVM = **+0.112**, CI 95% [0.083, 0.140] (`reports/significance.json`).
- Số câu test bị đoán sai: PhoBERT 177/3.166, Linear SVM 341/3.166.
- **Câu khen dạng phủ định** ("trong trường thì không ai bằng thầy"): UIT-VSFC không có mẫu câu này, nên bản PhoBERT đầu tiên (v1) đoán Neutral. Bản hiện tại (v2) bổ sung 50 câu viết tay **chỉ vào train** (`data/augment/negated_praise_train.csv`: 40 câu khen phủ định + 10 câu chê đối chứng dạng "không ai …"). Kết quả trên bộ 20 câu thử riêng (`data/augment/negated_praise_probe.csv`, `reports/probe_negated_praise.json`): v1 đúng 75%, **v2 đúng 95%**, Linear SVM + regex đúng 40%. Trên test, v2 so với v1 chênh −0.003 Macro-F1, CI 95% [−0.017, +0.013], tức không có khác biệt có ý nghĩa. Xem doc 04 §13.

### Phân loại chủ đề (thử nghiệm)

- **Cách làm.** Một đầu phân loại chủ đề (Giảng viên / Chương trình học / Cơ sở vật chất / Khác) được đặt trên encoder đóng băng của PhoBERT cảm xúc. Mô hình chạy một lượt là ra cả cảm xúc lẫn chủ đề.
- **Huấn luyện.** Chạy `python -m src.dl.train_topic --config configs/config.yaml`.
- **Hiển thị.** App và `src.predict --model models/phobert` tự hiển thị chủ đề khi có `models/phobert_topic/`.
- **Kết quả test.** Macro-F1 0.711, thấp hơn TF-IDF + SVM (0.737); paired bootstrap Δ −0.026, CI 95% [−0.053, +0.001]. Chi tiết ở doc 04 §14.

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
