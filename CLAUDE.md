# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Dự án

Dự án phân loại cảm xúc 3 lớp cho phản hồi sinh viên tiếng Việt, dùng bộ UIT-VSFC (`uitnlp/vietnamese_students_feedback`, ở revision ghim trong `configs/config.yaml`). Nhãn: `0 Negative`, `1 Neutral`, `2 Positive`.

Hai nhánh mô hình dùng chung phần dữ liệu, đánh giá và phục vụ:

- **ML cơ sở** (chạy CPU): TF-IDF + MultinomialNB / LogisticRegression / LinearSVC, trong `src/train.py`.
- **Deep learning** (tùy chọn): fine-tune `vinai/phobert-base-v2`, tách từ bằng VnCoreNLP, trong `src/dl/`. Đặc tả ở `docs/04-deep-learning-phobert.md`.

Quy tắc chọn mô hình:
- Luôn chọn theo **Macro-F1 trên validation**. Khi bằng điểm thì xét F1 của lớp Neutral, vì đây là lớp thiểu số.
- Ngoại lệ, mô hình đa tác vụ: quy tắc ngưỡng (`transformer.multitask.sentiment_gate`) được ưu tiên hơn "Macro-F1 cảm xúc cao nhất". Mô hình đang dùng chỉ vượt ngưỡng 0.0008 và có val Macro-F1 cảm xúc thấp hơn v2 (0.8791 so với 0.8830); nó được chọn vì có thêm đầu chủ đề.
- Chỉ `src/evaluate.py` được chạm vào tập test, và chỉ sau khi đã chọn xong mô hình.
- Không chọn mô hình, ngưỡng hay dữ liệu bổ sung dựa trên số liệu test.

Docs, README và chuỗi hiển thị cho người dùng viết bằng tiếng Việt. Tên biến, hàm trong code dùng tiếng Anh.

## Lệnh

Chạy mọi lệnh từ thư mục gốc repo bằng Python của venv (`.venv/Scripts/python` trên Windows). Venv thực tế là Python 3.13, dù README ghi 3.11. Mọi entry point đều là module và nhận `--config configs/config.yaml`.

```bash
.venv/Scripts/python -m pytest -q                                   # toàn bộ test, không cần mạng
.venv/Scripts/python -m pytest tests/test_predict.py::test_name -v  # chạy một test
.venv/Scripts/python -m src.data_loader --config configs/config.yaml
.venv/Scripts/python -m src.train --config configs/config.yaml       # grid search các mô hình ML
.venv/Scripts/python -m src.dl.train_transformer --config configs/config.yaml [--seeds 42 --max-epochs 1]
.venv/Scripts/python -m src.evaluate --config configs/config.yaml    # đánh giá trên test, mọi mô hình
.venv/Scripts/python -m src.predict --text "..." [--model models/phobert] [--json]
.venv/Scripts/python -m src.dl.probe --model phobert=models/phobert --out reports/probe_negated_praise
.venv/Scripts/python -m streamlit run app/streamlit_app.py
```

Dự án chưa cấu hình linter hay formatter.

Test trong repo chia hai loại:
- Test gắn marker `vncorenlp` tự bị skip (do `tests/conftest.py`) khi chưa có `models/vncorenlp/VnCoreNLP-1.2.jar`.
- Các test DL còn lại dùng mô hình và tokenizer giả, rất nhỏ, trong `tests/dl_fixtures.py` (`FakeSegmenter`, `build_tiny_transformer_artifact`). Chúng cần torch + transformers nhưng không cần mạng hay GPU.

## Kiến trúc

**Luồng xử lý:**
1. `data_loader`: tải đúng revision vào `data/raw/`, kiểm tra schema, null và câu trùng.
2. `preprocessing`.
3. Đặc trưng và mô hình.
4. `evaluate`.
5. `predict` / Streamlit.

**Phiên bản tiền xử lý là "hợp đồng" giữa lúc train và lúc dự đoán.** `src/preprocessing.py` định nghĩa hai cấu hình, mỗi cấu hình có chuỗi phiên bản được ghi vào metadata của mô hình:
- `PREPROCESSING_VERSION = "1.0.0"`: dùng cho mô hình TF-IDF. Có thêm `normalize_positive_negation_idioms`, tức regex viết lại các thành ngữ khen dạng phủ định như "không ai bằng".
- `PHOBERT_PREPROCESSING_VERSION = "phobert-1.0.0"`: chỉ chuẩn hóa NFC và chuyển chữ thường, không dùng regex thành ngữ. Bước tách từ VnCoreNLP nằm bên trong pipeline DL.

`src/predict.py::validate_metadata` từ chối nạp artifact có phiên bản không khớp với `model_type`. Khi đổi hành vi tiền xử lý, phải tăng phiên bản rồi train lại. Không âm thầm thay đổi đầu ra của một phiên bản đã phát hành.

**Artifact:**
- **ML:** `models/sentiment_pipeline.joblib` cùng `models/metadata.json`. File joblib là một sklearn `Pipeline`; TF-IDF chỉ fit trên train hoặc trên từng fold CV.
- **PhoBERT:** thư mục `models/phobert/` chứa trọng số HF, tokenizer và `metadata.json`. Metadata có `model_type: "transformer"`, temperature, tóm tắt các seed và mã băm của dữ liệu bổ sung.
  - Chỉ `metadata.json` được commit. Trọng số nằm trong gitignore, phải tự train để có.
  - `models/vncorenlp/` (file jar + bộ tách từ) cũng nằm trong gitignore và phải tải thủ công (xem README §5b).
- `load_model_artifacts` chọn nhánh như sau: nếu `model_path.is_dir()` thì nạp PhoBERT, ngược lại nạp joblib.

**`TransformerSentimentPipeline` (`src/dl/predictor.py`) bắt chước API của sklearn** (`classes_`, `predict`, `predict_proba`). Nhờ vậy `predict.py`, `evaluate.py` và app xử lý hai nhánh như nhau.
- LinearSVC chỉ trả decision score, không giả lập xác suất.
- Xác suất của PhoBERT đã được hiệu chỉnh bằng temperature scaling, với T fit trên logits của tập validation.

**Huấn luyện DL (`src/dl/train_transformer.py`):**
- Vòng lặp PyTorch thuần: AdamW, warmup tuyến tính, fp16 AMP, grad clip, early stopping theo Macro-F1 trên validation.
- Chạy lưới `class_weight × seeds` lấy từ config. Chọn cấu hình có Macro-F1 validation trung bình cao nhất, rồi chọn seed tốt nhất trong cấu hình đó, sau đó fit temperature.
- Kết quả tách từ được cache ở `data/processed/phobert_seg_<split>.csv`. Cache chỉ hợp lệ khi khớp phiên bản tiền xử lý và danh sách câu.

**Mô hình chính hiện tại là PhoBERT đa tác vụ (`src/dl/multitask.py`, `src/dl/train_multitask.py`):**
- `RobertaForMultiTask` có hai đầu ra: cảm xúc và chủ đề. Metadata ghi `architecture: "multitask"` và `topic_temperature`.
- Train ra `models/phobert_mt`. Lệnh `--promote` copy sang `models/phobert` chỉ khi đạt ngưỡng cảm xúc trong `transformer.multitask.sentiment_gate`; trước đó bản cũ được sao lưu ở `models/phobert_v2`.
- Pipeline có hai thuộc tính `has_topic` và `is_multitask`. Mọi nơi dùng chủ đề đều kiểm tra `has_topic`.
- `src/aspects.py` (không phụ thuộc torch) tách câu thành vế, gán chủ đề cho từng vế rồi gộp theo chủ đề. Kết quả nằm trong `predict_comment()["aspects"]`.
- Nhánh TF-IDF cũng tách được chủ đề nhờ `models/candidates/svm_topic_baseline.joblib` (TF-IDF + LinearSVC, tiền xử lý ML 1.0.0), nạp bằng `predict.load_topic_svm` và truyền qua `predict_comment(..., topic_model=...)`. Khi đó mỗi chủ đề có `score_type: "decision_score"` và `scores`, `confidence=None`: không giả lập xác suất.
- Không chỉnh quy tắc tách vế dựa trên `data/augment/multi_topic_eval.csv`, vì đó là bộ đánh giá.
- Các bộ câu thử và bộ đánh giá được liệt kê trong `transformer.protected_eval_files`; `load_train_augmentation` báo lỗi nếu dữ liệu bổ sung trùng với chúng.
- `--promote` từ chối khi thiếu `model.safetensors`, và thay thư mục bằng cách đổi tên (`.new`/`.old`). Trên Windows hãy tắt app Streamlit trước khi promote.
- `src.evaluate` so sánh mô hình hiện tại với `models/phobert_v2` (key `phobert_vs_v2` trong `significance.json`), chỉ để báo cáo.

**(Cũ, cách D) Đầu phân loại chủ đề (`src/dl/topic_head.py`, `src/dl/train_topic.py`):**
- Logistic Regression 4 lớp đặt trên vector `<s>` của encoder PhoBERT cảm xúc (đóng băng).
- `TransformerSentimentPipeline.forward` cache lượt chạy gần nhất, nên cảm xúc và chủ đề dùng chung một lượt.
- Artifact `models/phobert_topic/` được ghim bằng sha256 của `models/phobert/model.safetensors`. `load_transformer_pipeline` bỏ qua đầu chủ đề cũ, chỉ ghi cảnh báo chứ không báo lỗi.
- Train lại mô hình cảm xúc thì phải chạy lại `src.dl.train_topic`.

**Dữ liệu bổ sung chỉ cho train (`src/dl/augmentation.py`):**
- Các file liệt kê trong `transformer.augment_train_files` chỉ được nối vào tập train.
- Khi nạp, nếu có câu bổ sung nào (sau chuẩn hóa) trùng với validation hoặc test thì báo lỗi.
- `data/augment/*_probe.csv` là bộ câu thử riêng, chạy bằng `src/dl/probe.py`. Tuyệt đối không đưa bộ này vào train.

**Theo dõi các lần chạy:**
- Mỗi lần train có một mã `run_YYYYMMDD_HHMMSS[_dl]`, ghi kết quả vào `reports/runs/<run_id>/` và nối thêm một dòng vào `reports/experiments.csv` (không bao giờ ghi đè).
- `evaluate.py` ghi các file sau:
  - `reports/metrics.csv`
  - `evaluation_summary.json`
  - `error_analysis*.csv`
  - `significance.json` (paired bootstrap Macro-F1, PhoBERT so với SVM)

**App Streamlit:**
- Nạp PhoBERT (tùy chọn) qua `st.cache_resource`. Thiếu torch, Java hoặc trọng số thì tự quay về Linear SVM.
- torch/transformers chỉ được import khi cần, để nhánh ML chạy được mà không cần chúng. Phải giữ tính chất này: không import torch ở đầu module bên ngoài `src/dl/`.

## Các bẫy môi trường (Windows)

- **VnCoreNLP chạy qua pyjnius nên cần JVM.** `src/dl/segmentation.py::_ensure_java_home` tự dò `JAVA_HOME` từ lệnh `java`.
- **Mỗi tiến trình chỉ khởi động được JVM một lần**, nên backend tách từ được cache ở mức module.
- **`py_vncorenlp` tự đổi thư mục làm việc khi khởi tạo.** Wrapper khôi phục lại cwd sau đó.
- **Dòng "access violation" in ra khi JVM khởi động là nhiễu vô hại** do faulthandler sinh ra.
- **`src/dl/__init__.py` đặt `USE_HUB_KERNELS=0`.** Nếu không, hub kernels của transformers sẽ gọi HF Hub trong lúc chạy CUDA và gây lỗi HTTP 429 giữa chừng khi train. Đặt `HF_HUB_OFFLINE=1` khi train hoặc chạy app với mô hình đã cache.
- **Console Windows dùng cp1252.** Đặt `PYTHONIOENCODING=utf-8` khi in tiếng Việt từ script.
- **Phải cài torch từ index CUDA trước rồi mới cài `requirements-dl.txt`:** `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

## Quy trình làm việc

- **Nhánh:** `main` là nhánh phát hành, `develop` là nhánh tích hợp. Nhánh tính năng được đưa vào `develop` qua PR.
- **Thiết kế và kế hoạch:** nằm trong `docs/` và `docs/superpowers/plans/`.
