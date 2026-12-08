# 04. Mở rộng Deep Learning: Fine-tune PhoBERT

> **Trạng thái:** Đã triển khai và huấn luyện (2026-12-07, run `run_20261207_152220_dl`); kết quả ở §12.
> **Quan hệ với docs 01–03:** Đây là **hướng mở rộng** có chủ đích. Pipeline TF-IDF + NB/LR/SVM giữ nguyên làm **baseline** và vẫn chạy được trên CPU, không cần PyTorch. Ràng buộc "không dùng Deep Learning" trong 01/03 được thay bằng: *"nhánh ML truyền thống không dùng DL; nhánh DL là phần mở rộng tùy chọn, mô tả ở 04"*.

## 1. Động cơ

Kết quả baseline đã khoá (run `run_20261125_094442`):

| Mô hình | Val Macro-F1 | Test Macro-F1 | Test Accuracy | Test F1 Neutral |
|---|---:|---:|---:|---:|
| Linear SVM (winner) | 0.775 | 0.729 | 0.892 | 0.354 |
| Logistic Regression | 0.764 | 0.731 | 0.886 | 0.363 |

- Lớp **Neutral** (chỉ 4% tập train, khoảng 460 câu) là điểm nghẽn. 38% câu Neutral trên test bị đoán thành Negative, 33% thành Positive.
- Nhiều lỗi là câu cần hiểu ngữ cảnh, không có từ cảm xúc rõ ràng ("phần lớn chỉ là lý thuyết và bài tập"). Bag-of-ngrams không biểu diễn được loại câu này. Bản thân `normalize_idioms` là một mẹo regex để vá lỗi phủ định của mô hình tuyến tính.
- Câu ngắn: trung vị 11 từ, p99 khoảng 52 từ. Phần cứng có RTX 4060 8GB.

**Mục tiêu:** tăng **Macro-F1** trên validation/test so với Linear SVM, đặc biệt là **F1 Neutral**, đồng thời giữ nguyên giao thức đánh giá (chọn trên validation, test chỉ chạy một lần).
**Không cam kết** con số cụ thể. Mọi metric phải đến từ log thực nghiệm.

## 2. Mô hình

| Thành phần | Lựa chọn |
|---|---|
| Base model | `vinai/phobert-base-v2` (RoBERTa-base, khoảng 135M tham số, pretrain trên tiếng Việt đã tách từ) |
| Head | `AutoModelForSequenceClassification`, `num_labels=3`, `id2label = {0: Negative, 1: Neutral, 2: Positive}` |
| Tách từ | **VnCoreNLP RDRSegmenter** (cùng công cụ đã dùng khi pretrain PhoBERT, chạy bằng Java) |
| Loss | Cross-entropy, có/không `class_weight="balanced"` (xem thí nghiệm) |
| Hiệu chỉnh xác suất | Temperature scaling, fit trên logits validation |

Không thuộc phạm vi phiên bản này: PhoBERT-large, LLM, ensemble ML + DL, phân tích theo khía cạnh, chỉnh ngưỡng riêng cho lớp Neutral (chỉ ghi nhận là hướng tiếp theo nếu cần).

## 3. Tiền xử lý cho nhánh DL

```text
Raw sentence → NFC → xoá ký tự điều khiển, chuẩn hoá khoảng trắng → lowercase
             → (KHÔNG normalize_idioms) → VnCoreNLP wseg → PhoBERT tokenizer (BPE)
```

- Dùng lại `preprocess_from_config` với cấu hình `{"unicode": "NFC", "lowercase": true, "word_segmentation": false, "normalize_idioms": false}`.
- **Tắt `normalize_idioms`.** Phép chèn "rất tốt tuyệt vời" làm câu bị méo; Transformer tự xử lý được phủ định theo ngữ cảnh.
- **Tách từ là bước nội bộ của mô hình DL**, do predictor thực hiện, không thuộc `preprocessing_config`. Vì vậy `word_segmentation` vẫn là `false`, còn thông tin bộ tách từ được ghi ở trường `segmenter` trong metadata.
- Đầu ra của VnCoreNLP có thể gồm nhiều câu. Phải **nối tất cả các câu bằng dấu cách**, không được bỏ câu nào.
- Phiên bản tiền xử lý: `PHOBERT_PREPROCESSING_VERSION = "phobert-1.0.0"`, khác với `"1.0.0"` của nhánh ML.
- Câu đã tách từ của các split được cache tại `data/processed/phobert_seg_<split>.csv`, có cột `sentence_seg`. Cache bị bỏ nếu khác `PHOBERT_PREPROCESSING_VERSION`.

## 4. Huấn luyện

**Cấu hình** (`configs/config.yaml`, section mới `transformer`; nhánh ML không đọc section này):

```yaml
transformer:
  base_model: vinai/phobert-base-v2
  max_length: 128            # p99 khoảng 52 từ; dùng dynamic padding
  learning_rate: 2.0e-5
  train_batch_size: 32
  eval_batch_size: 64
  epochs: 6
  warmup_ratio: 0.1
  weight_decay: 0.01
  grad_clip: 1.0
  early_stopping_patience: 2 # tính theo epoch, theo dõi val Macro-F1
  fp16: true                 # chỉ khi có CUDA
  seeds: [42, 43, 44]
  class_weight: [null, balanced]
  output_dir: models/phobert
  segmenter:
    backend: py_vncorenlp    # được chốt ở Task 0 của kế hoạch
    save_dir: models/vncorenlp
```

**Vòng lặp:** PyTorch thuần, không dùng HF `Trainer`, để kiểm soát loss có trọng số và việc chọn checkpoint.
- Tối ưu bằng AdamW, scheduler linear warmup, autocast fp16 trên CUDA, gradient clipping 1.0.
- Cuối mỗi epoch đánh giá **val Macro-F1** và giữ trạng thái tốt nhất (hoà thì xét val F1 Neutral). Dừng sớm sau `patience` epoch không cải thiện.
- Trọng số lớp `balanced`: `w_c = N / (K · n_c)`, tính trên train.

**Thí nghiệm** (ghi vào `reports/experiments.csv` cùng định dạng hiện có):

| ID | Thay đổi | Mục tiêu |
|---|---|---|
| DL01 | PhoBERT, CE không trọng số, 3 seed | Baseline DL |
| DL02 | PhoBERT, CE `balanced`, 3 seed | Cải thiện Neutral |

**Chọn cấu hình:** lấy cấu hình (DL01 hoặc DL02) có **trung bình val Macro-F1 qua 3 seed** cao nhất. Trong cấu hình đó, seed có val Macro-F1 cao nhất trở thành artifact đã khoá. Ghi từng seed vào `reports/runs/<run_id>/dl_seeds.csv`; mean ± std của từng cấu hình vào `reports/runs/<run_id>/summary.json` và trường `seed_summary` của metadata.

**Temperature scaling:** tìm `T > 0` minimise NLL của `softmax(logits_val / T)` trên validation, lưu vào metadata. Phép này không đổi argmax, nên không ảnh hưởng metric phân loại.

## 5. Artifact và metadata

```text
models/phobert/               # gitignore, trừ metadata.json
  config.json, model.safetensors, tokenizer files   # save_pretrained
  metadata.json
models/vncorenlp/             # gitignore: VnCoreNLP jar + models
```

`models/phobert/metadata.json` gồm các khoá bắt buộc hiện có (`model_name`, `run_id`, `label_mapping`, `preprocessing_config`, `preprocessing_version`) và thêm:
`model_type: "transformer"`, `model_key: "phobert"`, `experiment_id`, `base_model`, `max_length`, `temperature`, `seed`, `segmenter: {backend, name: "vncorenlp-rdrsegmenter"}`, `train_params`, `validation_metrics` (cùng key với metadata SVM: `val_macro_f1`, `val_neutral_f1`, `val_negative_f1`, `val_positive_f1`, `val_accuracy`), `seed_summary`, `dataset_revision`, `config_hash`, `git_commit`, `python_version`, `package_versions` (thêm `torch`, `transformers`).

`validate_metadata` kiểm tra `preprocessing_version` theo `model_type`: `"transformer"` → `"phobert-1.0.0"`, còn lại → `"1.0.0"`.

## 6. Suy luận

- `TransformerSentimentPipeline` có cùng interface với sklearn: `classes_ = [0, 1, 2]`, `predict(texts)`, `predict_proba(texts)`. Đầu vào là chuỗi đã qua `preprocess_from_config`; predictor tự tách từ, tokenize (truncate ở `max_length`) và chạy batch.
- Nhờ vậy `src/predict.py::predict_comment` và `_extract_scores` dùng được **không đổi**: `score_type = "probability"`, `confidence` là xác suất đã hiệu chỉnh.
- `load_model_artifacts(model_path, ...)`: nếu `model_path` là **thư mục** thì nạp transformer từ đó và đọc `model_path/metadata.json`. Nếu là file thì giữ hành vi joblib cũ.
- `torch` và `transformers` chỉ được **import lười** khi nạp mô hình transformer. Khi không cài thì nhánh ML, CLI và test ML vẫn chạy bình thường.
- Thiết bị: CUDA nếu có, ngược lại CPU.

## 7. Đánh giá

- `run_evaluation` thêm ứng viên `phobert` nếu `models/phobert/metadata.json` tồn tại và import được torch. Ứng viên này dùng **preprocessing của riêng nó**. Các dòng thêm vào: `metrics.csv` (model_key `phobert`), `evaluation_summary.json`, `reports/error_analysis_phobert.csv`. Phần `error_analysis.csv` của winner ML giữ nguyên.
- Kiểm định ý nghĩa: **paired bootstrap** hiệu Macro-F1 trên test giữa PhoBERT và Linear SVM, 1000 lần lấy mẫu, seed 42. Kết quả (`delta`, `ci_low`, `ci_high` 95%, `p_value` một phía) ghi vào `reports/significance.json`.
- Latency đo trên cùng máy, ghi rõ thiết bị (`cpu`/`cuda`) vào `evaluation_summary.json`.
- Vẫn giữ nguyên tắc: không đổi lựa chọn dựa trên test.

## 8. Dashboard

- Thêm bộ chọn mô hình gồm **PhoBERT** (nếu artifact nạp được) và **Linear SVM**. Mặc định là mô hình có `val_macro_f1` cao hơn. Đây là lựa chọn dựa trên validation, không dựa trên test.
- Với PhoBERT: hiển thị xác suất % kèm ghi chú "xác suất đã hiệu chỉnh nhiệt độ trên validation" và ẩn panel giải thích TF-IDF.
- Thiếu torch, Java, VnCoreNLP hoặc artifact thì app hiển thị cảnh báo và dùng Linear SVM, **không crash**.
- Mô hình và segmenter được nạp một lần qua `st.cache_resource`.

## 9. Môi trường

- `requirements-dl.txt` (tách khỏi `requirements.txt`): `torch` (wheel CUDA 12.6), `transformers`, `py_vncorenlp`. Cài torch bằng lệnh `pip install torch --index-url https://download.pytorch.org/whl/cu126`.
- Cần Java ≥ 8 để chạy VnCoreNLP (máy hiện có Java 24).
- Lưu ý `py_vncorenlp` có thể `os.chdir` vào `save_dir` khi khởi tạo. Wrapper **phải khôi phục cwd**, vì repo dùng nhiều đường dẫn tương đối.

## 10. Kiểm thử

- Test DL dùng `pytest.importorskip("torch")`, một RoBERTa ngẫu nhiên siêu nhỏ và tokenizer WordLevel dựng cục bộ, cùng segmenter giả. Không cần Internet, Java hay GPU.
- Test tích hợp VnCoreNLP thật được đánh dấu `@pytest.mark.vncorenlp` và tự skip khi thiếu Java hoặc model.
- Toàn bộ test hiện có phải tiếp tục pass khi **không** cài torch.

## 11. Tiêu chí nghiệm thu

- [ ] `python -m src.dl.train_transformer --config configs/config.yaml` chạy DL01 và DL02 (3 seed mỗi cấu hình), lưu `models/phobert/` cùng metadata đầy đủ.
- [ ] `python -m src.evaluate` báo cáo 4 mô hình, có `significance.json` và `error_analysis_phobert.csv`.
- [ ] `python -m src.predict --model models/phobert --text "..."` trả về nhãn và xác suất.
- [ ] Streamlit chọn được PhoBERT/SVM; thiếu torch hoặc artifact thì quay về SVM.
- [ ] `pytest -q` pass cả khi có và khi không có torch.
- [ ] README và docs 01/03 được cập nhật bằng số liệu thật từ log; không điền số giả định.

## 12. Kết quả thực nghiệm (2026-12-07)

Môi trường: RTX 4060 Laptop 8GB, torch 2.14.1+cu126, transformers 5.26.0, VnCoreNLP 1.2 (`py_vncorenlp`). Mỗi run khoảng 4–5 phút (khoảng 48 giây/epoch).

**Validation, 3 seed mỗi cấu hình** (mean ± std: `models/phobert/metadata.json` → `seed_summary`, đã commit; từng seed: `reports/runs/run_20261207_152220_dl/dl_seeds.csv`, thư mục `runs/` không commit):

| Cấu hình | Val Macro-F1 (mean ± std) | Val F1 Neutral (mean ± std) | Từng seed (42 / 43 / 44) |
|---|---:|---:|---|
| **DL01** — CE không trọng số | **0.8807 ± 0.0034** | **0.7119 ± 0.0085** | 0.876 / 0.882 / 0.884 |
| DL02 — CE `balanced` | 0.8737 ± 0.0037 | 0.6913 ± 0.0118 | 0.879 / 0.873 / 0.869 |

→ Chọn **DL01**; artifact khoá là seed 44 (best epoch 6), temperature **T = 1.465**. Không quan sát thấy lợi ích của trọng số lớp cho lớp Neutral: DL02 thấp hơn DL01 ở cả hai metric, nhưng chênh lệch nhỏ (0.007 Macro-F1, 0.02 F1 Neutral) so với độ lệch chuẩn và chỉ có 3 seed, nên chưa đủ để kết luận trọng số lớp có hại.

**Test (đánh giá một lần, sau khi khoá):**

| Mô hình | Test Macro-F1 | Accuracy | F1 Neg | F1 Neu | F1 Pos | Neutral P / R |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM (baseline) | 0.729 | 0.892 | 0.913 | 0.354 | 0.920 | 0.445 / 0.293 |
| **PhoBERT-base-v2** | **0.844** | **0.944** | **0.959** | **0.610** | **0.962** | 0.703 / 0.539 |

- Paired bootstrap (1000 lần lấy mẫu, seed 42): ΔMacro-F1 = **+0.114**, CI 95% **[0.085, 0.143]**, p < 0.001.
- Confusion matrix PhoBERT (hàng = thật; Neg/Neu/Pos): `[[1364, 22, 23], [33, 90, 44], [39, 16, 1535]]`. Neutral vẫn là lớp khó nhất (77/167 câu Neutral bị đoán sai).
- Latency: 1.74 ms/câu khi chạy batch trên CUDA (bao gồm tách từ VnCoreNLP), so với 0.013 ms/câu của SVM trên CPU.
- Ví dụ thử thủ công (không thuộc tập test, không có trong báo cáo lỗi): câu khen dạng phủ định "trong trường thì không ai bằng thầy" bị PhoBERT đoán Neutral (46,5%), trong khi Linear SVM có regex `normalize_idioms` dành riêng cho mẫu câu này. Hướng tiếp theo nếu cần: bổ sung mẫu dạng này vào tập train, hoặc chỉnh ngưỡng riêng cho lớp Neutral (ngoài phạm vi phiên bản này).

**Ghi chú kỹ thuật phát sinh khi triển khai:**
- transformers ≥ 5 kèm gói `kernels` tải kernel GELU từ Hugging Face Hub ở mỗi lượt forward trên CUDA. Lần huấn luyện đầu tiên dừng ở epoch 3 do HTTP 429. `src/dl/__init__.py` mặc định đặt `USE_HUB_KERNELS=0`.
- `py_vncorenlp.download_model` cần `wget` (Windows không có); README có lệnh tải thủ công. pyjnius cần `JAVA_HOME`; segmenter tự dò từ `java` trên PATH.

## 13. Bổ sung dữ liệu câu khen dạng phủ định (v2, 2026-12-07)

**Vấn đề (v1).** Câu "trong trường thì không ai bằng thầy" bị đoán Neutral (46,5%), với logits gần 0 (−0.54 / 0.60 / 0.07). Nguyên nhân nằm ở độ phủ của dữ liệu:
- UIT-VSFC (cả train, validation và test) có **0** câu chứa "không ai bằng".
- Các câu dạng "không/chẳng (có) ai…" có 15 câu trong train, **14 câu là Negative** ("không ai hiểu", "không ai nghe được"…).
- Câu này không có từ khen nào; khi thêm từ khen ("không ai **dạy hay** bằng thầy") thì v1 đoán Positive 95%.
- Linear SVM không có regex `normalize_idioms` cũng đoán Negative. Regex làm SVM đúng bằng cách chèn "rất tốt tuyệt vời" vào câu.

**Cách làm.**
- `data/augment/negated_praise_train.csv` gồm 50 câu viết tay, chỉ thêm vào **train**: 40 câu khen dạng phủ định ("không ai bằng / sánh kịp / qua được", "không có giảng viên nào … bằng", "không chê vào đâu được", "chẳng bao giờ nhàm chán", "không ai muốn nghỉ học"…), 10 câu chê đối chứng ("không ai hiểu gì cả", "không thầy nào cho điểm khắt khe bằng", "chưa thấy môn nào tổ chức tệ bằng"…).
- Khai báo bằng `transformer.augment_train_files` trong config. `src/dl/augmentation.py` từ chối mọi câu trùng validation/test (so khớp sau khi chuẩn hoá chữ hoa, Unicode, khoảng trắng, dấu câu cuối). Metadata ghi số dòng và sha256 của file (`train_augmentation`).
- Validation và test **không đổi**, nên metric so sánh trực tiếp được với v1.
- Bộ câu thử riêng `data/augment/negated_praise_probe.csv` gồm 20 câu (12 khen phủ định, 6 câu chê dùng "không ai/không có…", 2 câu trung lập), viết khác với câu bổ sung và không trùng với train. Bộ này chỉ dùng để chẩn đoán, không dùng để huấn luyện hay chọn mô hình. Chạy bằng `python -m src.dl.probe`.
- Tiêu chí chọn v2, chốt **trước khi** xem test: val Macro-F1 không kém v1 quá mức dao động giữa các seed **và** điểm probe tăng.

**Kết quả (run `run_20261207_161246_dl`).**

| | v1 (`run_20261207_152220_dl`) | v2 (có bổ sung) |
|---|---:|---:|
| DL01 val Macro-F1 (mean ± std, 3 seed) | 0.8807 ± 0.0034 | 0.8760 ± 0.0054 |
| DL02 val Macro-F1 (mean ± std) | 0.8737 ± 0.0037 | 0.8717 ± 0.0046 |
| Mô hình khoá: cấu hình / seed / val Macro-F1 / T | DL01 / 44 / 0.884 / 1.465 | DL01 / 44 / 0.883 / 1.448 |
| **Probe: đúng tất cả (20)** | 75% | **95%** |
| Probe: khen phủ định (12) / chê (6) / trung lập (2) | 8 / 6 / 1 | **12** / 6 / 1 |
| Test Macro-F1 / Accuracy / F1 Neutral | 0.844 / 0.944 / 0.610 | 0.841 / 0.944 / 0.602 |
| Test: số câu sai (trên 3.166) | 177 | 177 |

- Test v2 − v1 (paired bootstrap, chỉ để báo cáo): ΔMacro-F1 = −0.003, CI 95% [−0.017, +0.013], p = 0.63, tức không có khác biệt có ý nghĩa. Hai mô hình khác nhau ở 46 câu (`reports/significance.json` → `phobert_vs_svm`, `phobert_v2_vs_v1`).
- Bốn câu v1 sai giờ đều đúng: "trong trường thì không ai bằng thầy", "không ai bằng", "trong trường không có giảng viên nào dạy hay bằng thầy", "cô dạy thì chẳng có gì để phàn nàn". Không có câu chê đối chứng nào bị đoán thành khen.
- **Giới hạn:** bộ thử chỉ có 20 câu, nên đây là tín hiệu định hướng, không có ý nghĩa thống kê. Câu thử số 0 và 1 khá gần với vài câu bổ sung ("ở trường này không ai bằng thầy"), nên bằng chứng cho khả năng tổng quát hoá chủ yếu đến từ hai câu có cách diễn đạt khác mà v1 từng sai (số 2 "không có giảng viên nào dạy hay bằng" và số 7 "chẳng có gì để phàn nàn"). Câu trung lập "lớp có bốn mươi bạn , không ai được miễn thi" vẫn bị đoán Negative ở cả v1 và v2.
- Bản v1 được giữ tại `models/phobert_v1/` (gitignore) để so sánh hoặc quay lại.

## 14. Phân loại chủ đề bằng đầu phân loại trên encoder đóng băng (run `run_20261208_093514`)

Thiết kế: `docs/superpowers/specs/2026-12-08-topic-head-design.md` (cách D).

**Cách làm**
- Đóng băng toàn bộ PhoBERT cảm xúc v2. Mô hình chạy đúng một lượt và lấy ra hai thứ: logits cảm xúc và vector đặc trưng 768 chiều.
- Train `StandardScaler + LogisticRegression` cho 4 chủ đề: Giảng viên, Chương trình học, Cơ sở vật chất, Khác.
- Lưới thử 16 cấu hình: cách lấy vector (`<s>` hoặc trung bình các token) × C ∈ {0.01, 0.1, 1, 10} × trọng số lớp. Chọn theo Macro-F1 trên validation.
- Artifact nằm ở `models/phobert_topic/` và được ghim vào sha256 của `models/phobert/model.safetensors`. Nếu mô hình cảm xúc được train lại thì đầu chủ đề cũ tự bị bỏ qua.
- Dự đoán cảm xúc giữ nguyên: các dòng cảm xúc trong `reports/metrics.csv` không đổi sau thay đổi này.

**Cấu hình được chọn:** token `<s>`, C = 1, không dùng trọng số lớp.

**Kết quả** (`reports/topic_metrics.csv`; tập test chỉ chạy một lần, sau khi đã chọn xong)

| Mô hình | Val Macro-F1 | Test Macro-F1 | Test Acc | F1 Giảng viên | F1 Chương trình | F1 Cơ sở vật chất | F1 Khác |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đầu chủ đề trên encoder PhoBERT đóng băng | 0.748 | 0.711 | 0.842 | 0.912 | 0.668 | 0.862 | 0.401 |
| TF-IDF + Linear SVM (mốc so sánh) | **0.751** | **0.737** | **0.862** | 0.922 | 0.702 | 0.916 | 0.408 |

- **So sánh với SVM.** Paired bootstrap (head − SVM) trên test: ΔMacro-F1 = −0.026, CI 95% [−0.053, +0.001] (`significance.json` → `topic_head_vs_svm`). Cách D **không tốt hơn** TF-IDF + SVM.
- **Lý do.** Encoder đã được fine-tune cho cảm xúc nên vector `<s>` chủ yếu mã hóa cảm xúc, còn chủ đề lại phụ thuộc nhiều vào từ khóa ("thầy", "phòng", "môn"), là thứ TF-IDF bắt rất tốt.
- **Xác suất bị quá tự tin.** Ví dụ "căng tin trường đồ ăn ngon" bị gán Chương trình học với 61%, và nhiều câu có xác suất 99–100%. Xác suất chủ đề chưa được hiệu chỉnh.
- **Một câu chỉ có một chủ đề.** "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém" chỉ ra một chủ đề duy nhất (Giảng viên 100%) và một cảm xúc (Tiêu cực). Xử lý câu nhiều chủ đề, bằng cách tách vế, là bước 2.
- **Theo quy tắc chọn mô hình** (Macro-F1 trên validation), SVM chủ đề nhỉnh hơn (0.751 so với 0.748). Hướng tiếp theo có hai lựa chọn: dùng SVM cho chủ đề, hoặc chuyển sang cách A (fine-tune riêng một PhoBERT cho chủ đề).

**Lệnh**

```powershell
.\.venv\Scripts\python.exe -m src.dl.train_topic --config configs/config.yaml   # vài phút; đặc trưng được cache trong data/processed
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml          # thêm reports/topic_metrics.csv
```

## 15. PhoBERT đa tác vụ (cảm xúc + chủ đề), dữ liệu cơ sở vật chất và tách câu nhiều chủ đề (run `run_20261208_100037_mt`)

Thiết kế: `docs/superpowers/specs/2026-12-08-multitask-aspects-design.md`. Phần này thay cho cách D (§14).

**Dữ liệu bổ sung.** Người dùng không có phản hồi thật, nên toàn bộ do Claude viết.

| File | Số câu | Phân bổ | Dùng để |
|---|---:|---|---|
| `data/augment/facility_train.csv` | 150 | 80 khen, 40 chê, 30 trung lập | Chỉ thêm vào train |
| `data/augment/facility_probe.csv` | 30 | — | Bộ câu thử riêng |
| `data/augment/multi_topic_eval.csv` | 80 | 55 câu 2 chủ đề, 10 câu 3 chủ đề, 15 câu đối chứng 1 chủ đề; nhãn theo từng chủ đề | Bộ đánh giá |

- **Không dùng để chọn mô hình:** các bộ câu thử và bộ đánh giá không bao giờ được dùng để chọn mô hình hay chỉnh quy tắc.
- **Kiểm tra trùng lặp:** không câu nào trùng với UIT-VSFC hay giữa các file với nhau.

**Huấn luyện.**
- Kiến trúc `RobertaForMultiTask`: một encoder dùng chung, hai đầu phân loại. Loss = CE(cảm xúc) + CE(chủ đề).
- Lưới thử:
  - MT01: trọng số lớp chủ đề = None.
  - MT02: trọng số lớp chủ đề = balanced.
  - Mỗi cấu hình chạy 3 seed.
- Early stopping theo trung bình Macro-F1 của hai tác vụ trên validation.
- **Ngưỡng chốt trước khi train:** Macro-F1 cảm xúc trung bình trên validation phải ≥ 0.8706 (= trung bình DL01 của v2, 0.8760, trừ độ lệch chuẩn giữa các seed, 0.0054).

| Cấu hình | Val cảm xúc (TB ± std) | Val chủ đề (TB ± std) | Đạt ngưỡng |
|---|---|---|---|
| **MT01** | 0.8714 ± 0.0060 | 0.8110 ± 0.0041 | Có |
| MT02 | 0.8698 ± 0.0072 | 0.8029 ± 0.0051 | Không |

- Chọn MT01, seed 42. Temperature: cảm xúc 1.31, chủ đề 1.29.
- Mô hình đã được đưa lên `models/phobert`. Bản v2 được sao lưu ở `models/phobert_v2`.
- MT01 chỉ vượt ngưỡng **sát nút** (hơn 0.0008).
- Quy tắc ngưỡng được ưu tiên hơn quy tắc chung "val Macro-F1 cao nhất": val Macro-F1 cảm xúc của seed được chọn là 0.8791, thấp hơn v2 (0.8830). Đổi lại, mô hình có thêm đầu chủ đề.
- `--promote` chỉ chạy khi có `model.safetensors`; bản sao lưu chỉ được coi là hợp lệ khi có trọng số. `src.evaluate` ghi so sánh với `models/phobert_v2` vào key `phobert_vs_v2` (chỉ báo cáo).

**Kết quả test** (chỉ chạy một lần, sau khi đã chọn xong)
- **Chủ đề:** Macro-F1 0.798, SVM 0.734. Bootstrap +0.065, CI 95% [0.041, 0.088].
  - F1 từng lớp: Giảng viên 0.942, Chương trình học 0.781, Cơ sở vật chất 0.932, Khác 0.538.
  - Kết quả này xấp xỉ mức PhoBERT trong các bài báo (khoảng 0.80).
- **Cảm xúc:** Macro-F1 0.830, v2 0.841. Bootstrap −0.011, CI 95% [−0.028, +0.006], hai mô hình khác nhau ở 59 câu.
  - Mức giảm không có ý nghĩa thống kê. Tuy vậy lớp Neutral giảm từ 0.602 xuống 0.577. Đây là cái giá phải trả khi dùng một mô hình cho cả hai tác vụ.
- **Bộ câu thử cơ sở vật chất (30 câu):**
  - Cảm xúc đúng: đa tác vụ 100%, v2 90%, SVM 43%.
  - Chủ đề đúng: đa tác vụ 100%.
- **Bộ câu thử khen phủ định:** đa tác vụ 95%, bằng v2.
- **Lưu ý về bộ câu thử cơ sở vật chất:** câu train và câu thử do cùng một người (Claude) viết, cùng văn phong; một số câu thử gần giống câu train (chỉ khác vài từ). Bộ lọc rò rỉ chỉ chặn câu trùng hoàn toàn sau chuẩn hóa. Vì vậy 100% là con số lạc quan, không nên coi là độ chính xác trên phản hồi thật.

**Tách câu nhiều chủ đề** (`src/aspects.py`, đánh giá bằng `src/dl/aspect_eval.py`)
- **Cách tách:**
  - Tách tại dấu câu và dấu phẩy.
  - Tách trước "nhưng (mà)" và "tuy nhiên" khi các từ này nằm giữa vế.
  - "còn", "song", "và" chỉ tách khi đứng sau dấu phẩy, nên "phòng học còn bụi" (còn = vẫn) không bị tách.
- **Cách gán chủ đề:**
  - Mỗi vế lấy chủ đề có xác suất cao nhất của mô hình, nhưng chỉ xét các chủ đề có từ khóa xuất hiện trong vế (từ điển viết sẵn, không chỉnh theo kết quả đánh giá). **Lưu ý minh bạch:** trước khi viết từ điển, khoảng 15 dòng đầu của `multi_topic_eval.csv` đã được xem qua, nên từ điển không hoàn toàn "mù" với bộ đánh giá; số liệu dưới đây có thể hơi lạc quan.
  - Vế không có từ khóa thì lấy chủ đề của vế trước.
- **Gộp:** các vế cùng chủ đề được gộp lại, rồi phân loại cảm xúc cho phần gộp. Câu chỉ có một nhóm chủ đề thì giữ nguyên dự đoán của cả câu.

| 80 câu đánh giá | Cặp (chủ đề, cảm xúc) F1 | Chủ đề F1 | Đúng hoàn toàn |
|---|---:|---:|---:|
| Tách vế | **0.863** | **0.923** | **71.3%** |
| Cả câu một chủ đề | 0.409 | 0.664 | 17.5% |
| Chỉ 65 câu nhiều chủ đề: tách vế | 0.858 | 0.925 | 67.7% |
| Chỉ 15 câu đối chứng: tách vế / cả câu | 0.903 / 0.933 | | 86.7% / 93.3% |

Các lỗi còn lại (`reports/aspect_eval.csv`; chưa sửa, vì chỉnh quy tắc theo chính bộ đánh giá sẽ làm kết quả bị thổi phồng):
- **"và" không có dấu phẩy không được tách** (5 câu), ví dụ "thầy dạy rất tâm huyết và phòng học cũng rất sạch sẽ".
- **"đăng ký học phần" bị gán Chương trình học thay vì Khác** (4 câu), vì "học phần" nằm trong từ điển của Chương trình học.
- **Vế ẩn chủ đề không theo sau vế trước**, ví dụ "ngồi trong đó nóng quá" thực ra nói về cơ sở vật chất.
- **Vài câu đối chứng một chủ đề bị tách thành hai.**
- **Cảm xúc của vế ngắn đôi khi sai**, ví dụ "giáo trình thì rất đầy đủ" bị đoán Tiêu cực vì nằm sau "nhưng".

Sửa sau review (dựa trên ví dụ tự đặt, không dựa trên bộ đánh giá; số liệu bộ đánh giá đo lại không đổi):
- Dấu `.;!?` dính liền chữ cái phía sau ("hay.phòng") được coi là chỗ ngắt câu; dính chữ số ("8.5") thì không.
- `NON_FACILITY_PHRASES` ("phòng đào tạo", "bảng điểm", "bàn bạc", "mạng xã hội", "đèn đỏ", …) bị bỏ qua khi so từ khóa Cơ sở vật chất. Trước đây "phòng đào tạo … máy chiếu hỏng" mất chủ đề Cơ sở vật chất; giờ giữ cả hai.
- Từ khóa nhiều âm tiết ("cơ sở vật chất", "máy chiếu", "giảng viên"…) được so khớp cả khi sai/thiếu dấu, nên "cở sở vật chất" vẫn nhận ra. Từ khóa một âm tiết vẫn phải đúng dấu, vì bỏ dấu thì "cô" trùng "có", "bàn" trùng "bạn".

Muốn cải thiện thì cần một bộ dev riêng (khác bộ đánh giá) để chỉnh quy tắc, hoặc dữ liệu thật có nhãn theo từng chủ đề để train một mô hình ABSA.

**Lệnh**

```powershell
.\.venv\Scripts\python.exe -m src.dl.train_multitask --config configs/config.yaml   # ~25 phút trên RTX 4060
.\.venv\Scripts\python.exe -m src.dl.train_multitask --config configs/config.yaml --promote
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.dl.probe --probe data/augment/facility_probe.csv --model mt=models/phobert --out reports/probe_facility
.\.venv\Scripts\python.exe -m src.dl.aspect_eval --model models/phobert --out reports/aspect_eval
```
