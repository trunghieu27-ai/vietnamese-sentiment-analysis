# 01. Tổng quan và kiến trúc hệ thống

> **Trạng thái:** Tài liệu thiết kế; chưa có kết quả huấn luyện.  
> **Định hướng đã chốt:** Machine Learning truyền thống + **TF-IDF** là nhánh baseline; nhánh ML truyền thống không dùng Deep Learning.
> **Cập nhật 2026-12-07:** bổ sung nhánh mở rộng **Deep Learning (fine-tune PhoBERT + tách từ VnCoreNLP)**, tùy chọn và không thay thế baseline — xem [04-deep-learning-phobert.md](04-deep-learning-phobert.md).

## 1. Mục tiêu và phạm vi

Xây dựng hệ thống **Vietnamese Sentiment Analysis** phân loại phản hồi tiếng Việt thành ba nhãn:

| ID | Nhãn | Ý nghĩa |
|---|---|---|
| `0` | Negative | Tiêu cực |
| `1` | Neutral | Trung lập |
| `2` | Positive | Tích cực |

- **Dữ liệu:** UIT-VSFC (phản hồi của sinh viên); trường `sentence` là đầu vào, `sentiment` là nhãn cần dự đoán. `topic` chỉ phục vụ phân tích dữ liệu trong phiên bản đầu.
- **Biểu diễn đặc trưng:** `TfidfVectorizer`, ưu tiên word unigram + bigram; thử nghiệm character n-gram nếu cần.
- **Mô hình so sánh:** Multinomial Naive Bayes, Logistic Regression, Linear SVM.
- **Sản phẩm:** mô hình đã lưu, báo cáo so sánh, dashboard trực quan và giao diện dự đoán bằng Streamlit.
- **Không thuộc phạm vi (nhánh ML):** Deep Learning (nằm ở nhánh mở rộng, doc 04); huấn luyện word embedding bằng neural network; phân tích cảm xúc theo khía cạnh; nhận diện chủ đề như một đầu ra độc lập.

## 2. Kiến trúc và pipeline

### Huấn luyện

```mermaid
flowchart TD
  A[UIT-VSFC: train / validation / test] --> B[Kiểm tra dữ liệu + EDA trên train]
  B --> C[Tiền xử lý tiếng Việt]
  C --> D[TF-IDF: fit trên train]
  D --> E[Pipeline TF-IDF + NB / Logistic Regression / Linear SVM]
  E --> T[GridSearchCV: fit lại TF-IDF trong từng fold train]
  T --> F[Chọn cấu hình bằng validation Macro-F1]
  F --> G[Đánh giá cuối trên test]
  G --> H[Lưu pipeline, metadata và báo cáo]
```

**Quy tắc quan trọng:** chỉ `fit` TF-IDF trên **train**, sau đó `transform` validation/test bằng chính vectorizer ấy. Với cross-validation, cần đưa TF-IDF vào `sklearn.Pipeline` để tránh rò rỉ dữ liệu giữa các fold. Không sử dụng test để chọn mô hình.

### Dự đoán sau triển khai

```mermaid
flowchart LR
  A[Bình luận mới] --> B[Tiền xử lý giống train]
  B --> C[TF-IDF đã lưu: transform]
  C --> D[Mô hình ML đã huấn luyện]
  D --> E[Negative / Neutral / Positive]
  E --> F[Streamlit hiển thị kết quả]
```

## 3. Ví dụ trực quan

**Đầu vào:** `"Giảng viên dạy RẤT dễ hiểu!!!"`

1. **Chuẩn hóa:** `giảng viên dạy rất dễ hiểu!!!`.
2. **Tách từ (nếu bật):** ví dụ `giảng_viên dạy rất dễ_hiểu !!!`.
3. **TF-IDF:** chuyển thành vector sparse, chẳng hạn `[0, 0.31, 0, 0.62, ...]` (**số minh họa**).
4. **Linear SVM:** sử dụng trọng số đã học từ dữ liệu gán nhãn để chọn một trong ba lớp.
5. **Đầu ra mong đợi của ví dụ:** `Positive` (**minh họa, không phải kết quả dự đoán đã chạy**).

TF-IDF **không tự hiểu cảm xúc**; nó tính trọng số thống kê từ/ngữ, còn bộ phân loại học liên hệ giữa những đặc trưng đó và nhãn.

## 4. Tech Stack và môi trường phát triển

| Thành phần | Công nghệ | Nhiệm vụ |
|---|---|---|
| Runtime | Python 3.11, `venv`, `pip` | Môi trường chạy CPU, cô lập dependency |
| Dataset | Hugging Face `datasets` | Tải UIT-VSFC theo revision, giữ nguyên split |
| Data/EDA | pandas, NumPy, SciPy | Bảng dữ liệu, thống kê, ma trận sparse |
| Tiền xử lý | `unicodedata`, `re` (thư viện chuẩn) | Chuẩn hóa Unicode, khoảng trắng, chữ thường |
| Tách từ (tùy chọn) | Underthesea | Chỉ bật nếu xác minh phiên bản/chức năng không dùng neural network |
| Feature extraction | Scikit-learn `TfidfVectorizer` | Word/character n-gram, giữ ma trận sparse |
| Classification | Scikit-learn | MultinomialNB, LogisticRegression, LinearSVC |
| Tuning | `GridSearchCV`, `StratifiedKFold` | Tìm hyperparameter trên train |
| Evaluation | `sklearn.metrics` | Macro-F1, Accuracy, F1 từng lớp, confusion matrix |
| Visualization | Matplotlib, Seaborn, Plotly, `TruncatedSVD` | EDA, TF-IDF 2D, báo cáo mô hình |
| Configuration | PyYAML (`yaml.safe_load`) | Cấu hình dataset, preprocessing, train, seed |
| Artifacts & logs | Joblib, JSON, CSV, `logging` | Lưu pipeline, metadata, kết quả thí nghiệm |
| Application | Streamlit | Dashboard và dự đoán trực tiếp |
| Development & QA | Jupyter, Pytest | Notebook khám phá, kiểm thử tự động |
| Version control | Git, GitHub | Quản lý code, docs, config và dependency lock |
| Deployment | Local CPU; Docker tùy chọn | Chạy demo, chưa yêu cầu server riêng |

### Dependency dự kiến (`requirements.txt`)

```text
datasets
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
plotly
joblib
PyYAML
streamlit
jupyter
pytest
```

Underthesea là dependency tùy chọn, không đưa vào môi trường mặc định. Chỉ thêm khi xác minh được cơ chế tách từ và dependency phù hợp yêu cầu không neural network. Baseline dùng tách theo khoảng trắng kết hợp n-gram, không phụ thuộc Underthesea. Không cần PyTorch, TensorFlow, CUDA, FastAPI, React/Vue, database hay MLflow cho phiên bản đầu.

Chọn Python 3.11 làm môi trường mục tiêu; danh sách trên chưa khóa version. Khi triển khai, kiểm tra cài đặt và chạy test trên môi trường sạch, ghi lại phiên bản chính xác trong `requirements-lock.txt`. Không giả định các bản mới nhất đã tương thích.

## 5. Cấu trúc repository đề xuất

```text
vietnamese-sentiment-analysis/
├── docs/
│   ├── 01-overview-and-architecture.md
│   ├── 02-data-and-training.md
│   └── 03-evaluation-and-deployment.md
├── configs/config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_analysis.ipynb
│   └── 03_experiments.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── visualization.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   ├── sentiment_pipeline.joblib
│   └── metadata.json
├── reports/
│   ├── metrics.csv
│   ├── experiments.csv
│   ├── error_analysis.csv
│   ├── runs/
│   └── figures/
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_pipeline.py
│   └── test_predict.py
├── app/streamlit_app.py
├── .gitignore
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

Notebook chỉ dùng khám phá và thử nghiệm; logic chính nằm trong `src/` để train và inference dùng chung. Không commit `.venv/`, cache, dataset raw/processed hoặc artifact dung lượng lớn; commit code, config, docs và lockfile. Chỉ chia sẻ dataset/artifact khi điều kiện cấp phép cho phép.

**Đầu ra cuối cùng:** một `sklearn.Pipeline` chứa TF-IDF + classifier đã huấn luyện; hàm tiền xử lý phải được áp dụng nhất quán và được phiên bản hóa. Không hiển thị kết quả dự đoán giả nếu chưa có artifact mô hình. Chi tiết train và config ở [02](02-data-and-training.md); đánh giá, test và lệnh triển khai ở [03](03-evaluation-and-deployment.md).
