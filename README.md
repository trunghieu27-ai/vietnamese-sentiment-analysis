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

### Mô hình hiện tại: PhoBERT đa tác vụ (cảm xúc + chủ đề), run `run_20261208_100037_mt`

- **Cấu trúc.** Một PhoBERT-base-v2 fine-tune toàn bộ, có hai đầu ra: 3 nhãn cảm xúc và 4 chủ đề (Giảng viên / Chương trình học / Cơ sở vật chất / Khác).
- **Dữ liệu train.** Ngoài UIT-VSFC, train có thêm 50 câu khen phủ định và 150 câu cơ sở vật chất do Claude viết (`data/augment/`, chỉ thêm vào train).
- **Huấn luyện và chọn mô hình:**
  - Lệnh: `python -m src.dl.train_multitask --config configs/config.yaml`, rồi `--promote` để thay mô hình chính.
  - Chọn mô hình theo validation, với ngưỡng cảm xúc chốt trước khi train (val Macro-F1 cảm xúc ≥ 0.8706).
  - Lưu ý: quy tắc ngưỡng được ưu tiên hơn quy tắc "val Macro-F1 cao nhất" của dự án. Mô hình hiện tại chỉ vượt ngưỡng 0.0008, và val Macro-F1 cảm xúc của nó (0.879) thấp hơn v2 (0.883). Nó được chọn vì có thêm khả năng phân loại chủ đề, không phải vì cảm xúc tốt hơn.
  - Bản v2 (chỉ cảm xúc) được sao lưu ở `models/phobert_v2/`.

**Cảm xúc** (`reports/metrics.csv`)

| Mô hình | Val Macro-F1 | Test Macro-F1 | Test Accuracy | Test F1 Neutral | Latency (ms/câu, batch) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 0.696 | 0.647 | 0.863 | 0.170 | 0.011 (CPU) |
| Logistic Regression | 0.764 | 0.731 | 0.886 | 0.363 | 0.011 (CPU) |
| Linear SVM | 0.775 | 0.729 | 0.892 | 0.354 | 0.011 (CPU) |
| PhoBERT v2 (chỉ cảm xúc, bản trước) | 0.883 | 0.841 | 0.944 | 0.602 | 1.53 (CUDA) |
| **PhoBERT đa tác vụ (hiện tại)** | 0.879 | 0.830 | 0.940 | 0.577 | 1.53 (CUDA) |

- PhoBERT đa tác vụ − Linear SVM = **+0.101**, CI 95% [0.070, 0.131].
- Đa tác vụ − v2 = −0.011, CI 95% [−0.028, +0.006]. Mức chênh này không có ý nghĩa thống kê, nhưng cảm xúc có nhích xuống một chút, nhất là lớp Neutral (`reports/significance.json`).

**Chủ đề** (`reports/topic_metrics.csv`)

| Mô hình | Val Macro-F1 | Test Macro-F1 | Test Acc | F1 Giảng viên | F1 Chương trình | F1 Cơ sở vật chất | F1 Khác |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Linear SVM | 0.754 | 0.734 | 0.861 | 0.922 | 0.700 | 0.903 | 0.410 |
| **PhoBERT đa tác vụ** | **0.817** | **0.798** | **0.894** | **0.942** | **0.781** | **0.932** | **0.538** |

- PhoBERT − SVM = **+0.065**, CI 95% [0.041, 0.088].

**Bình luận nhiều chủ đề.**
- `src/aspects.py` tách câu theo dấu câu, dấu phẩy và các từ nối "nhưng", "tuy nhiên". Mỗi vế được gán một chủ đề; vế không có từ khóa chủ đề thì lấy chủ đề của vế trước.
- Kết quả cuối trả về cảm xúc riêng cho từng chủ đề, ví dụ "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém" → Giảng viên: Tích cực · Cơ sở vật chất: Tiêu cực.
- Kết quả trên 80 câu đánh giá viết tay (`data/augment/multi_topic_eval.csv`, `reports/aspect_eval.json`):

| | Cặp (chủ đề, cảm xúc) F1 | Phát hiện chủ đề F1 | Đúng hoàn toàn |
|---|---:|---:|---:|
| Tách vế | **0.863** | **0.923** | **71%** |
| Cả câu một chủ đề | 0.409 | 0.664 | 18% |
| 15 câu đối chứng (một chủ đề): tách vế / cả câu | | | 87% / 93% |

- "Cả câu một chủ đề" là **mức sàn**, không phải đối thủ ngang hàng: với câu có 2–3 chủ đề, cách này chắc chắn bỏ sót ít nhất một chủ đề.
- Trên câu chỉ có một chủ đề, tách vế lại **kém hơn** cả câu (87% so với 93% đúng hoàn toàn), vì đôi khi tách thừa.

**Bộ câu thử** (`reports/probe_*.json`)

| Bộ câu thử | Đa tác vụ | v2 | SVM |
|---|---:|---:|---:|
| Khen phủ định (20 câu) | 95% | 95% | 40% |
| Cơ sở vật chất (30 câu), cảm xúc | 100% | 90% | 43% |
| Cơ sở vật chất (30 câu), chủ đề | 100% | — | — |

- **Cần thận trọng với con số 100% của bộ câu thử cơ sở vật chất.** Cả 150 câu train lẫn 30 câu thử đều do Claude viết, cùng văn phong, và một số câu thử chỉ khác câu train vài từ. Hệ thống chỉ chặn câu trùng hoàn toàn, không chặn câu gần giống, nên bộ câu thử này đo khả năng nhớ mẫu nhiều hơn khả năng tổng quát. Muốn kiểm tra nghiêm túc cần câu thật do người khác viết.

**Giới hạn.** Toàn bộ dữ liệu bổ sung và các bộ đánh giá đều do Claude viết, không phải phản hồi thật, và có kích thước nhỏ. Các lỗi còn gặp khi tách vế:
- Câu nối bằng "và" mà không có dấu phẩy thì không được tách.
- "Đăng ký học phần" hay bị gán nhầm sang Chương trình học.
- Một số câu đối chứng chỉ có một chủ đề lại bị tách sai.
- Đã xử lý (không làm thay đổi số liệu trên bộ đánh giá): dấu chấm dính liền chữ ("hay.phòng") giờ được tách; các cụm như "bảng điểm", "bàn bạc", "mạng xã hội", "đèn đỏ", "phòng đào tạo" không còn bị tính là từ khóa cơ sở vật chất.

Chế độ **Linear SVM** trong app và CLI cũng tách theo chủ đề, dùng mô hình chủ đề TF-IDF + Linear SVM (`models/candidates/svm_topic_baseline.joblib`, tạo ra khi chạy `src.dl.train_multitask`). Độ chính xác thấp hơn PhoBERT (chủ đề test Macro-F1 0.734 so với 0.798), và mỗi chủ đề chỉ có decision score, không có xác suất %.

Chi tiết ở doc 04 §15.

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
