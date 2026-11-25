# 02. Dữ liệu, tiền xử lý, TF-IDF và huấn luyện

## 1. Bộ dữ liệu UIT-VSFC

**UIT-VSFC** là bộ phản hồi sinh viên tiếng Việt, có hai nhãn: `sentiment` (cảm xúc) và `topic` (chủ đề). Bản benchmark sử dụng các tập có sẵn:

| Split | Số mẫu | Mục đích |
|---|---:|---|
| Train | 11.426 | Fit TF-IDF và huấn luyện bộ phân loại |
| Validation | 1.583 | So sánh thuật toán, chọn hyperparameter |
| Test | 3.166 | Đánh giá cuối cùng, không dùng để tuning |
| **Tổng** | **16.175** | |

**Schema:** `sentence: string`, `sentiment: int` (`0=Negative`, `1=Neutral`, `2=Positive`), `topic: int` (`0=lecturer`, `1=training_program`, `2=facility`, `3=others`).

Nguồn: [UIT-VSFC dataset card](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) và [bài báo gốc KSE 2018](https://doi.org/10.1109/KSE.2018.8573337). Cần kiểm tra điều kiện cấp phép trước khi tái phân phối dữ liệu.

**Kiểm tra bắt buộc trước huấn luyện:** schema và nhãn, null/rỗng, trùng trong và giữa các split, phân bố sentiment, độ dài bình luận, Unicode và mẫu bất thường. Không tự động xóa/cân bằng dữ liệu benchmark mà không ghi nhận thay đổi.

### Tải và lưu dữ liệu

```python
from datasets import load_dataset

# revision lấy từ config: commit SHA đã xác minh để tái lập.
dataset = load_dataset("uitnlp/vietnamese_students_feedback", revision=revision)
train = dataset["train"].to_pandas()
val = dataset["validation"].to_pandas()
test = dataset["test"].to_pandas()
```

`src/data_loader.py` chịu trách nhiệm tải, kiểm tra schema/split và lưu snapshot theo từng split vào `data/raw/`; dữ liệu chuẩn hóa lưu ở `data/processed/` nếu cần. Ghi revision, số mẫu, checksum snapshot và thống kê chất lượng. Không chia ngẫu nhiên lại benchmark. EDA dùng train để ra quyết định; kiểm tra schema/trùng lặp giữa split được phép nhưng không dùng phân bố hoặc nhãn test để chọn đặc trưng. Khi phát hiện trùng giữa split, ghi nhận và báo cáo thay vì âm thầm sửa benchmark.

## 2. Tiền xử lý tiếng Việt

Pipeline mặc định:

```text
Raw sentence → Unicode NFC → Chuẩn hóa khoảng trắng → Lowercase
             → [Tách từ tiếng Việt: thí nghiệm tùy chọn] → Clean sentence
```

Ví dụ: `"Giảng viên dạy RẤT dễ hiểu!!!"` → `"giảng viên dạy rất dễ hiểu!!!"`; nếu dùng word segmentation có thể thành `"giảng_viên dạy rất dễ_hiểu !!!"` (chuỗi minh họa, phụ thuộc thư viện).

Baseline dùng `unicodedata.normalize("NFC", text)`, `re` và lowercase. Không bật Underthesea mặc định; chỉ chạy E03 nếu xác minh được phương pháp tách từ không dùng neural network. Word n-gram mặc định có thể biểu diễn âm tiết tiếng Việt, bigram giúp giữ cụm nhiều âm tiết.

**Không mặc định xóa** `không`, `chưa`, `rất`, `quá`, dấu tiếng Việt hoặc toàn bộ dấu câu vì có thể làm mất dấu hiệu cảm xúc. Dùng **chính xác cùng hàm xử lý** ở train, validation, test và inference.

## 3. Biểu diễn TF-IDF

TF-IDF biến câu thành vector sparse nhiều chiều:

\[
\operatorname{TFIDF}(t,d) = \operatorname{TF}(t,d)\times\operatorname{IDF}(t)
\]

Với scikit-learn và `smooth_idf=True`: `IDF(t) = ln((1 + N) / (1 + df(t))) + 1`.

| Cấu hình | Tham số ví dụ | Ý nghĩa |
|---|---|---|
| Word unigram | `analyzer='word', ngram_range=(1,1)` | Từng từ riêng lẻ |
| **Word unigram + bigram** | `analyzer='word', ngram_range=(1,2)` | Giữ cụm như `không tốt` |
| Character n-gram | `analyzer='char', ngram_range=(3,5)` | Khảo sát khả năng chịu lỗi viết |

Giữ ma trận dạng SciPy sparse (CSR); không gọi `.toarray()` trên toàn bộ tập. Dùng `token_pattern=r"(?u)\b\w+\b"` cho word analyzer nếu cần giữ token một ký tự.

Cấu hình khởi đầu: `min_df=2`, `max_df=0.98`, `sublinear_tf=True`, `norm='l2'`. Đây chỉ là tham số để thử, **không phải tối ưu đã được chứng minh**.

## 4. Huấn luyện và lựa chọn mô hình

| Mô hình | Vai trò | Tham số thử nghiệm |
|---|---|---|
| MultinomialNB | Baseline nhanh | `alpha`: 0.1 / 0.5 / 1.0 |
| LogisticRegression | Baseline tuyến tính, hỗ trợ xác suất | `C`: 0.1 / 1 / 10; `class_weight` |
| LinearSVC | Ứng viên chính cho dữ liệu TF-IDF sparse | `C`: 0.1 / 1 / 10; `class_weight` |

- So sánh các mô hình trên cùng split và cùng chính sách preprocessing.
- **Metric chọn mô hình:** validation **Macro-F1**; theo dõi thêm **F1 Neutral** vì đây là lớp ít mẫu.
- Thử `class_weight='balanced'` với Logistic Regression / LinearSVC; không áp dụng tham số này cho MultinomialNB.
- Dùng `GridSearchCV` và `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` **chỉ trên train**; mỗi fold fit TF-IDF riêng trong `Pipeline`. Không resample validation/test. Nếu thử cân bằng mẫu, chỉ áp dụng bên trong training fold.
- Sau khi chốt cấu hình của từng thuật toán và mô hình thắng cuộc bằng validation, khóa lựa chọn. Đánh giá các cấu hình đã khóa trên test một lần để báo cáo so sánh; không đổi lựa chọn dựa trên test. Giữ train-only fit trong giao thức này.

### Code minh họa tối thiểu

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

# X_train/X_val: các chuỗi đã được tiền xử lý NHƯ NHAU;
# y_train/y_val: các nhãn số 0, 1, 2.
models = {
    "nb": MultinomialNB(alpha=1.0),
    "lr": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "svm": LinearSVC(C=1.0, class_weight="balanced"),
}

results = {}
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)  # TF-IDF chỉ fit ở train
    pred = pipe.predict(X_val)
    results[name] = (f1_score(y_val, pred, average="macro", labels=[0, 1, 2], zero_division=0), pipe)

best_name = max(results, key=lambda name: results[name][0])
best_pipeline = results[best_name][1]
```

Đoạn mã chỉ minh họa phần huấn luyện; chưa tải dataset, chưa triển khai preprocessing hoặc chạy thực nghiệm thực tế.

## 5. Thí nghiệm cần thực hiện

| ID | Thay đổi | Mục tiêu |
|---|---|---|
| E01 | TF-IDF word unigram + 3 classifier | Thiết lập baseline |
| E02 | TF-IDF word (1,2) + 3 classifier | Đo ảnh hưởng bigram |
| E03 | Có/không tách từ tiếng Việt (tùy chọn, phi neural) | Đo ảnh hưởng preprocessing |
| E04 | TF-IDF character n-gram + LinearSVC | Đối chiếu loại feature |
| E05 | `class_weight` cho LR và SVM | Cải thiện lớp Neutral |

**Lưu ý thí nghiệm:** khi cần xác định nguyên nhân cải thiện, chỉ thay **một yếu tố** mỗi lần. Lưu seed, tham số, phiên bản thư viện, kích thước vocabulary, thời gian train và kết quả validation.


## 6. Cấu hình tập trung và tuning

`configs/config.yaml` (mẫu thiết kế; điền revision thực trước khi chạy):

```yaml
seed: 42
dataset:
  id: uitnlp/vietnamese_students_feedback
  revision: null  # Thay bằng commit SHA đã xác minh
preprocessing:
  unicode: NFC
  lowercase: true
  word_segmentation: false
tfidf:
  analyzer: word
  ngram_range: [1, 2]
  min_df: 2
  max_df: 0.98
  sublinear_tf: true
  norm: l2
training:
  cv_folds: 5
  scoring: f1_macro
  n_jobs: 2
  models: [nb, lr, svm]
search:
  nb_alpha: [0.1, 0.5, 1.0]
  linear_c: [0.1, 1.0, 10.0]
  class_weight: [null, balanced]
output:
  models_dir: models
  reports_dir: reports
```

Đọc bằng `yaml.safe_load`, validate cấu hình và chuyển `ngram_range` thành tuple. `revision: null` là placeholder; bản chạy chính thức phải lưu revision cụ thể. `n_jobs: 2` là mặc định thận trọng để tránh tăng RAM, có thể điều chỉnh theo CPU.

Ví dụ tuning Linear SVM (dùng cùng tiền xử lý cố định như code ở mục 4):

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                              max_df=0.98, sublinear_tf=True)),
    ("clf", LinearSVC(random_state=42)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(
    pipe,
    {"clf__C": [0.1, 1.0, 10.0],
     "clf__class_weight": [None, "balanced"]},
    scoring="f1_macro", cv=cv, n_jobs=2, refit=True,
)
search.fit(X_train, y_train)
val_pred = search.best_estimator_.predict(X_val)
val_f1 = f1_score(y_val, val_pred, average="macro", labels=[0, 1, 2], zero_division=0)
```

Tương tự, NB tìm `clf__alpha`; LR tìm `clf__C` và `clf__class_weight`. Nếu so sánh kiểu n-gram, chạy các thí nghiệm có cấu hình TF-IDF tương ứng; không làm thay đổi nhiều yếu tố trong cùng thí nghiệm ablation. Kiểm tra cảnh báo convergence. `refit=True` fit lại cấu hình tốt nhất trên toàn bộ train, không dùng validation/test. Chọn model thắng cuộc theo validation Macro-F1 (nếu hòa: F1 Neutral, rồi thời gian inference trên cùng môi trường).

## 7. Quản lý thí nghiệm

Mỗi lần chạy tạo `run_id` và thư mục `reports/runs/<run_id>/` chứa config snapshot, `cv_results.csv`, validation metrics, log, version Python/thư viện, revision dataset, Git commit, seed, số đặc trưng, thời gian train và thông tin máy. Ghi `reports/experiments.csv` với các cột: `run_id, experiment_id, model, feature_type, best_params, cv_macro_f1, val_macro_f1, val_neutral_f1, train_seconds, vocab_size, status`.

`src/train.py` chỉ tải train/validation để fit và chọn mô hình; lưu cấu hình/model của từng ứng viên đã khóa và pipeline thắng cuộc. `src/evaluate.py` chịu trách nhiệm đánh giá test sau khi khóa, xuất metrics và error analysis. Không ghi đè kết quả cũ mà không giữ run ID. Không cần MLflow; CSV/JSON và Git đủ cho quy mô này.
