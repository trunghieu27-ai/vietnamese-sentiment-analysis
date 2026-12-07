# PhoBERT Sentiment Extension — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm nhánh Deep Learning (fine-tune `vinai/phobert-base-v2` + tách từ VnCoreNLP) song song với pipeline TF-IDF + ML hiện có, tích hợp vào predict CLI, evaluate và Streamlit.

**Architecture:** Package mới `src/dl/` gồm segmenter (VnCoreNLP), predictor có cùng interface với sklearn (`TransformerSentimentPipeline`) và script train/temperature-scaling. `src/predict.py` rẽ nhánh khi `model_path` là thư mục. `src/evaluate.py` và app thêm ứng viên `phobert` nếu nạp được. torch/transformers chỉ import lười, nên nhánh ML vẫn chạy khi không cài chúng.

**Tech Stack:** Python 3.13, PyTorch (CUDA 12.6 wheel), `transformers`, `py_vncorenlp` (Java 24), scikit-learn, Streamlit, pytest.

**Spec:** [docs/04-deep-learning-phobert.md](../../04-deep-learning-phobert.md)

**Tiền điều kiện:** working tree đang có thay đổi chưa commit ở `app/streamlit_app.py`, `tests/test_streamlit_app.py` và `.streamlit/`. Người dùng phải commit hoặc stash chúng trước khi bắt đầu. Tạo nhánh `feature/phobert` từ `develop`.

## Global Constraints

- Base model: `vinai/phobert-base-v2`; `num_labels=3`; nhãn `{0: Negative, 1: Neutral, 2: Positive}`.
- `PHOBERT_PREPROCESSING_VERSION = "phobert-1.0.0"`; nhánh ML vẫn dùng `PREPROCESSING_VERSION = "1.0.0"`.
- Preprocessing DL: `{"unicode": "NFC", "lowercase": True, "word_segmentation": False, "normalize_idioms": False}`, sau đó predictor tự tách từ bằng VnCoreNLP.
- Hyperparameter mặc định: `max_length=128`, `learning_rate=2e-5`, `train_batch_size=32`, `eval_batch_size=64`, `epochs=6`, `warmup_ratio=0.1`, `weight_decay=0.01`, `grad_clip=1.0`, `early_stopping_patience=2`, `fp16=true` (chỉ khi có CUDA), `seeds=[42, 43, 44]`, `class_weight=[null, balanced]`.
- Thí nghiệm `DL01` (không trọng số) và `DL02` (`balanced`, `w_c = N / (K · n_c)`). Chọn cấu hình theo trung bình val Macro-F1 qua các seed, sau đó chọn seed tốt nhất trong cấu hình đó. Hoà thì xét val F1 Neutral.
- Artifact: `models/phobert/` (save_pretrained + `metadata.json`); VnCoreNLP ở `models/vncorenlp/`. Cả hai gitignore, trừ `models/phobert/metadata.json`.
- Không import `torch`/`transformers` ở top-level của module nào mà nhánh ML (`src/predict.py`, `src/evaluate.py`, `app/streamlit_app.py`) import.
- Test DL: `pytest.importorskip("torch")`; không cần mạng, Java hay GPU. Test VnCoreNLP thật dùng marker `vncorenlp`.
- Bootstrap: 1000 lần lấy mẫu, seed 42, CI 95%.
- Không điền số liệu giả vào docs/README; chỉ dùng số đọc từ log và report.

## Review Focus

1. `py_vncorenlp` `os.chdir` vào `save_dir` khi khởi tạo. Sau khi tạo segmenter, `os.getcwd()` phải bằng giá trị trước đó, vì đường dẫn tương đối `models/...` sẽ hỏng (test ở Task 2).
2. Bình luận nhiều câu hoặc có xuống dòng: VnCoreNLP trả về nhiều câu, kết quả phải chứa token của **mọi** câu (Task 2).
3. Bình luận dài hơn `max_length` token phải được truncate, không raise lỗi (Task 3).
4. Thiếu Java, model VnCoreNLP hoặc artifact PhoBERT: app hiện cảnh báo và dùng SVM, không crash (Task 7).
5. Môi trường không có torch: `import src.predict`, `src.evaluate` và app vẫn chạy; test DL tự skip (Task 4, Task 6).

---

### Task 0: Môi trường DL và chốt backend VnCoreNLP

**Files:**
- Create: `requirements-dl.txt`
- Modify: `.gitignore`, `configs/config.yaml`

- [ ] **Step 1:** Tạo `requirements-dl.txt` gồm `torch`, `transformers`, `py_vncorenlp`, `safetensors`, kèm comment dòng đầu: `# Cài torch trước: pip install torch --index-url https://download.pytorch.org/whl/cu126`.
- [ ] **Step 2:** Cài vào `.venv`. Verify: `.venv/Scripts/python.exe -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available())"`. Expected: in ra version và `True`.
- [ ] **Step 3:** Tải VnCoreNLP: `python -c "import py_vncorenlp, os; os.makedirs('models/vncorenlp', exist_ok=True); py_vncorenlp.download_model(save_dir=os.path.abspath('models/vncorenlp'))"`, rồi thử `py_vncorenlp.VnCoreNLP(annotators=['wseg'], save_dir=<abs>).word_segment('giảng viên dạy rất dễ hiểu. phòng học nóng')`. Expected: hai chuỗi có `giảng_viên`, `dễ_hiểu`, `phòng_học`. **Ghi lại cwd trước và sau** để xác nhận hiện tượng chdir.
  - Nếu `py_vncorenlp` không cài được hoặc không chạy được (pyjnius trên Py3.13/Windows): dùng package `vncorenlp` (wrapper server, `VnCoreNLP(jar_path, annotators="wseg")`, `.tokenize(text) -> list[list[str]]`) và ghi `backend: vncorenlp_server` trong config. Task 2 hiện thực đúng backend đã chốt. Báo lại cho người dùng nếu cả hai đều thất bại.
- [ ] **Step 4:** Thêm vào `.gitignore`: `models/vncorenlp/`, `models/phobert/*`, `!models/phobert/metadata.json`. Thêm section `transformer:` vào `configs/config.yaml` y như spec §4, với `segmenter.backend` là giá trị đã chốt. Đăng ký marker trong `pyproject`/`pytest.ini` (tạo `pytest.ini` nếu chưa có): `markers = vncorenlp: requires Java + VnCoreNLP model`.
- [ ] **Step 5:** Chạy `pytest -q`. Expected: toàn bộ test hiện có pass.
- [ ] **Step 6:** Commit `chore(dl): add DL requirements, transformer config, gitignore`.

### Task 1: Version tiền xử lý DL và validate metadata theo `model_type`

**Files:**
- Modify: `src/preprocessing.py`, `src/predict.py:29-69` (`validate_metadata`)
- Test: `tests/test_predict.py`, `tests/test_preprocessing.py`

**Interfaces:**
- Produces: `src.preprocessing.PHOBERT_PREPROCESSING_VERSION: str = "phobert-1.0.0"`, `src.preprocessing.PHOBERT_PREPROCESSING_CONFIG: dict` (giá trị theo Global Constraints); `validate_metadata` chấp nhận `model_type == "transformer"`.

- [ ] **Step 1: Viết test fail**

```python
def test_validate_metadata_transformer_uses_phobert_version():
    meta = {**_sample_metadata(), "model_type": "transformer",
            "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
            "preprocessing_config": dict(PHOBERT_PREPROCESSING_CONFIG)}
    validate_metadata(meta)  # không raise
    with pytest.raises(ValueError, match="Phiên bản tiền xử lý"):
        validate_metadata({**meta, "preprocessing_version": PREPROCESSING_VERSION})
    with pytest.raises(ValueError, match="Phiên bản tiền xử lý"):
        validate_metadata({**meta, "model_type": "sklearn"})

def test_phobert_config_disables_idioms():
    out = preprocess_from_config("Thầy dạy thì KHÔNG AI BẰNG", PHOBERT_PREPROCESSING_CONFIG)
    assert out == "thầy dạy thì không ai bằng"
```

(`_sample_metadata()` là helper sẵn có hoặc dict metadata tối thiểu như trong `tests/test_streamlit_app.py`.)

- [ ] **Step 2:** `pytest tests/test_predict.py tests/test_preprocessing.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Thêm hai hằng số vào `src/preprocessing.py`. Trong `validate_metadata`: `expected = PHOBERT_PREPROCESSING_VERSION if metadata.get("model_type") == "transformer" else PREPROCESSING_VERSION`, giữ nguyên thông báo lỗi.
- [ ] **Step 4:** `pytest -q`. Expected: PASS toàn bộ.
- [ ] **Step 5:** Commit `feat(dl): versioned PhoBERT preprocessing and model_type-aware metadata validation`.

### Task 2: Segmenter VnCoreNLP

**Files:**
- Create: `src/dl/__init__.py` (rỗng, không import torch), `src/dl/segmentation.py`
- Test: `tests/test_dl_segmentation.py`

**Interfaces:**
- Produces:
  - `class VnCoreNLPSegmenter: __init__(self, save_dir: str | Path, backend: str = "py_vncorenlp", _word_segment: Callable[[str], list[str]] | None = None)`; `segment(self, texts: list[str]) -> list[str]`.
  - `_word_segment` là hook để test inject: nhận 1 chuỗi, trả về list câu đã tách từ. Khi `None` thì khởi tạo backend thật **lười** ở lần gọi đầu tiên.
  - `get_segmenter(transformer_cfg: dict) -> VnCoreNLPSegmenter`: đọc `segmenter.backend` và `segmenter.save_dir`, resolve `save_dir` thành đường dẫn tuyệt đối theo project root.
  - `SegmenterUnavailableError(RuntimeError)`: raise khi thiếu Java hoặc model; thông báo tiếng Việt nêu cách cài.

- [ ] **Step 1: Viết test fail**

```python
def test_segment_joins_all_sentences():
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: ["giảng_viên dạy hay .", "phòng_học nóng"])
    assert seg.segment(["x"]) == ["giảng_viên dạy hay . phòng_học nóng"]

def test_segment_empty_backend_output_returns_empty_string():
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: [])
    assert seg.segment(["..."]) == [""]

def test_segment_preserves_order_and_length():
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: [t.upper()])
    assert seg.segment(["a", "b", "c"]) == ["A", "B", "C"]

def test_missing_model_dir_raises_unavailable(tmp_path):
    seg = VnCoreNLPSegmenter(tmp_path / "nope")
    with pytest.raises(SegmenterUnavailableError):
        seg.segment(["giảng viên"])

@pytest.mark.vncorenlp
def test_real_vncorenlp_segments_and_restores_cwd():
    cwd = os.getcwd()
    seg = get_segmenter(load_config("configs/config.yaml")["transformer"])
    out = seg.segment(["giảng viên dạy rất dễ hiểu.\nphòng học nóng"])
    assert os.getcwd() == cwd
    assert "giảng_viên" in out[0] and "phòng_học" in out[0]
```

Trong `tests/conftest.py`, tự skip marker `vncorenlp` khi `shutil.which("java") is None` hoặc thiếu `models/vncorenlp/VnCoreNLP-1.2.jar`.

- [ ] **Step 2:** `pytest tests/test_dl_segmentation.py -v`. Expected: FAIL (module chưa tồn tại).
- [ ] **Step 3:** Hiện thực. Khởi tạo backend trong `try/finally` lưu và khôi phục `os.getcwd()`. Kiểm tra `save_dir` tồn tại và có jar trước khi gọi backend; thiếu thì raise `SegmenterUnavailableError`. Mỗi text thay `\n` bằng `" "` trước khi segment, rồi `" ".join(sentences)`.
- [ ] **Step 4:** `pytest tests/test_dl_segmentation.py -v -m "vncorenlp or not vncorenlp"`. Expected: PASS (bao gồm test thật nếu Task 0 đã tải model).
- [ ] **Step 5:** Commit `feat(dl): VnCoreNLP word segmenter wrapper`.

### Task 3: `TransformerSentimentPipeline` + save/load

**Files:**
- Create: `src/dl/predictor.py`, `tests/dl_fixtures.py`
- Test: `tests/test_dl_predictor.py`

**Interfaces:**
- Consumes: `VnCoreNLPSegmenter.segment` (Task 2), `PHOBERT_PREPROCESSING_*` (Task 1).
- Produces:
  - `class TransformerSentimentPipeline: __init__(self, model, tokenizer, segmenter, max_length: int = 128, temperature: float = 1.0, device: str | None = None, batch_size: int = 64)`; thuộc tính `classes_ = np.array([0, 1, 2])`; `logits(self, texts: list[str]) -> np.ndarray` (shape `(n, 3)`, chưa chia T); `predict_proba(self, texts) -> np.ndarray` (`softmax(logits / temperature)`); `predict(self, texts) -> np.ndarray[int]`.
  - `encode(tokenizer, segmented: list[str], max_length: int) -> BatchEncoding` (truncation=True, padding="longest"). Hàm này được train dùng lại.
  - `save_transformer_artifacts(pipeline, output_dir: Path, metadata: dict) -> None` (`model.save_pretrained`, `tokenizer.save_pretrained`, ghi `metadata.json` UTF-8, `ensure_ascii=False`).
  - `load_transformer_pipeline(model_dir: str | Path, segmenter: VnCoreNLPSegmenter | None = None, device: str | None = None) -> tuple[TransformerSentimentPipeline, dict]`: đọc metadata, gọi `validate_metadata`, lấy `temperature` và `max_length` từ metadata. Nếu `segmenter is None` thì dùng `segmentation.get_segmenter(load_config()["transformer"])`. Phải gọi qua module (`from src.dl import segmentation`), không dùng `from ... import get_segmenter`, để test ở Task 4 monkeypatch được.
- `tests/dl_fixtures.py`: `make_tiny_model_dir(tmp_path) -> Path`. Hàm này dựng tokenizer WordLevel (`tokenizers`) từ vocab cố định gồm các token trong `SAMPLE_SENTENCES` cộng `<s> </s> <pad> <unk>`, bọc bằng `PreTrainedTokenizerFast`, và `RobertaForSequenceClassification(RobertaConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=37, max_position_embeddings=140, num_labels=3, pad_token_id=<pad id>))` với `torch.manual_seed(0)`, rồi save_pretrained. Thêm `FakeSegmenter.segment = lambda texts: list(texts)`.

- [ ] **Step 1: Viết test fail** (đầu file: `torch = pytest.importorskip("torch")`)

```python
def test_predict_proba_shape_and_sums(tiny_pipe):
    p = tiny_pipe.predict_proba(["giảng viên dạy hay", "phòng học nóng"])
    assert p.shape == (2, 3) and np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert set(tiny_pipe.predict(["giảng viên dạy hay"])) <= {0, 1, 2}

def test_temperature_changes_confidence_not_argmax(tiny_pipe):
    texts = ["giảng viên dạy hay", "phòng học nóng"]
    base = tiny_pipe.predict_proba(texts); tiny_pipe.temperature = 5.0
    hot = tiny_pipe.predict_proba(texts)
    assert (base.argmax(1) == hot.argmax(1)).all() and hot.max(1).max() <= base.max(1).max()

def test_long_input_is_truncated(tiny_pipe):
    assert tiny_pipe.predict([" ".join(["hay"] * 1000)]).shape == (1,)

def test_save_load_roundtrip(tmp_path, tiny_pipe):
    save_transformer_artifacts(tiny_pipe, tmp_path / "m", _transformer_metadata(temperature=1.7))
    loaded, meta = load_transformer_pipeline(tmp_path / "m", segmenter=FakeSegmenter())
    assert loaded.temperature == 1.7 and meta["model_type"] == "transformer"
    assert np.allclose(loaded.predict_proba(["dạy hay"]), _with_T(tiny_pipe, 1.7).predict_proba(["dạy hay"]), atol=1e-5)
```

`_transformer_metadata()` là helper trong test: các khoá bắt buộc + `model_type`, `model_key="phobert"`, `max_length=128`, `temperature`, `preprocessing_version=PHOBERT_PREPROCESSING_VERSION`.

- [ ] **Step 2:** `pytest tests/test_dl_predictor.py -v`. Expected: FAIL (module chưa tồn tại).
- [ ] **Step 3:** Hiện thực. Chạy inference trong `torch.inference_mode()`, `model.eval()`, chia batch theo `batch_size`. Device mặc định `"cuda" if torch.cuda.is_available() else "cpu"`.
- [ ] **Step 4:** `pytest tests/test_dl_predictor.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(dl): sklearn-compatible PhoBERT inference pipeline`.

### Task 4: Tích hợp `src/predict.py`

**Files:**
- Modify: `src/predict.py:71-93` (`load_model_artifacts`), `_build_arg_parser` (help text)
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `load_transformer_pipeline` (Task 3).
- Produces: `load_model_artifacts(model_path, metadata_path)`. Nếu `Path(model_path).is_dir()` thì import lười `src.dl.predictor` và trả về `load_transformer_pipeline(model_path)`; bỏ qua `metadata_path`. Nếu là file thì giữ hành vi cũ.

- [ ] **Step 1: Viết test fail**

```python
def test_predict_comment_transformer_dir_returns_probabilities(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model_dir = build_tiny_transformer_artifact(tmp_path)   # tests/dl_fixtures.py, temperature=1.0
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    res = predict_comment("Giảng viên dạy hay", model_path=model_dir)
    assert res["score_type"] == "probability"
    assert abs(sum(res["scores"].values()) - 1.0) < 1e-5 and res["confidence"] is not None
    assert res["cleaned_text"] == "giảng viên dạy hay"

def test_predict_module_imports_without_torch():
    code = "import sys; sys.modules['torch'] = None; import src.predict, src.evaluate"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

(Bổ sung `build_tiny_transformer_artifact(tmp_path) -> Path` vào `tests/dl_fixtures.py`. Hàm này gói `make_tiny_model_dir` + `save_transformer_artifacts`.)

- [ ] **Step 2:** `pytest tests/test_predict.py -v`. Expected: test đầu FAIL.
- [ ] **Step 3:** Hiện thực nhánh `is_dir()`; cập nhật help của `--model` thành "file .joblib hoặc thư mục PhoBERT".
- [ ] **Step 4:** `pytest -q`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(predict): load PhoBERT artifacts from model directory`.

### Task 5: Huấn luyện PhoBERT

**Files:**
- Create: `src/dl/train_transformer.py`
- Test: `tests/test_dl_train.py`

**Interfaces:**
- Consumes: `load_config`, `load_uit_vsfc` (data_loader); `preprocess_texts`, `PHOBERT_*`; `get_segmenter`; `encode`, `TransformerSentimentPipeline`, `save_transformer_artifacts`; `compute_metrics` (evaluate); `_get_git_commit`, `_get_package_versions`, `_compute_config_hash`, `_append_experiments_csv` (train).
- Produces:
  - `compute_class_weights(y: np.ndarray, num_classes: int = 3) -> np.ndarray`: `N / (K · n_c)`.
  - `fit_temperature(logits: np.ndarray, y: np.ndarray) -> float`: tối ưu `log T` bằng `torch.optim.LBFGS` trên NLL, trả về `T > 0`.
  - `load_segmented_splits(config: dict, segmenter) -> dict[str, pd.DataFrame]`: cột `sentence_seg`, `sentiment`; cache theo spec §3.
  - `train_one_run(transformer_cfg: dict, splits: dict, seed: int, class_weight: str | None, model_source: str | Path, device: str) -> dict`: trả về `{"state_dict", "val_metrics", "val_logits", "best_epoch", "train_seconds", "history"}`.
  - `run_transformer_training(config_path: str | Path = "configs/config.yaml", *, segmenter=None, model_source: str | None = None, seeds: list[int] | None = None, max_epochs: int | None = None) -> dict`: chạy DL01/DL02 × seeds; chọn theo Global Constraints; fit temperature trên val logits của run thắng; lưu `models/phobert/` + metadata đầy đủ theo spec §5; append `reports/experiments.csv` (mỗi cấu hình một dòng, `experiment_id` DL01/DL02, `model="PhoBERT"`, `feature_type="phobert_wseg"`, `vocab_size` = kích thước vocab tokenizer, `cv_macro_f1` để trống, `val_macro_f1` = mean qua các seed); ghi `reports/runs/<run_id>/dl_seeds.csv` (cột `experiment_id, seed, val_macro_f1, val_neutral_f1, best_epoch, train_seconds`) và `summary.json`. Trả về `{"run_id", "selected_experiment", "selected_seed", "output_dir"}`.
  - CLI: `python -m src.dl.train_transformer --config configs/config.yaml [--seeds 42 43] [--max-epochs N]`.

- [ ] **Step 1: Viết test fail** (`pytest.importorskip("torch")`)

```python
def test_compute_class_weights_balanced():
    w = compute_class_weights(np.array([0, 0, 0, 2, 2, 1]))
    assert np.allclose(w, [6 / 9, 6 / 3, 6 / 6])

def test_fit_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0); y = rng.integers(0, 3, 300)
    logits = rng.normal(size=(300, 3)); logits[np.arange(300), rng.integers(0, 3, 300)] += 8
    assert fit_temperature(logits, y) > 1.5

def test_run_transformer_training_smoke(tmp_path, monkeypatch):
    # config tạm: output_dir, reports_dir, processed_dir trỏ vào tmp_path; data = tests fixture CSV nhỏ
    out = run_transformer_training(cfg_path, segmenter=FakeSegmenter(),
                                   model_source=make_tiny_model_dir(tmp_path), seeds=[42], max_epochs=1)
    meta = json.loads((Path(out["output_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert meta["model_type"] == "transformer" and meta["preprocessing_version"] == "phobert-1.0.0"
    assert meta["temperature"] > 0 and out["selected_experiment"] in {"DL01", "DL02"}
    exp = pd.read_csv(tmp_path / "reports" / "experiments.csv")
    assert set(exp["experiment_id"]) >= {"DL01", "DL02"}
    loaded, _ = load_transformer_pipeline(out["output_dir"], segmenter=FakeSegmenter())
    assert loaded.predict(["dạy hay"]).shape == (1,)
```

Fixture dữ liệu: ghi `train.csv`, `validation.csv`, `test.csv` (mỗi file khoảng 12 câu, đủ 3 nhãn, lấy từ `SAMPLE_SENTENCES`) vào `raw_dir` tạm, để `load_uit_vsfc` đọc cache cục bộ, giống `test_load_uit_vsfc_uses_local_cached_csvs_without_network`.

- [ ] **Step 2:** `pytest tests/test_dl_train.py -v`. Expected: FAIL.
- [ ] **Step 3:** Hiện thực vòng lặp theo spec §4: AdamW (không áp weight decay cho bias/LayerNorm), `get_linear_schedule_with_warmup`, `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` khi `fp16` và có CUDA, `clip_grad_norm_`, shuffle bằng `torch.Generator().manual_seed(seed)`, gọi `transformers.set_seed(seed)`. Giữ `state_dict` tốt nhất trên CPU (deepcopy) để tránh OOM khi chạy nhiều seed. Giải phóng model và `torch.cuda.empty_cache()` giữa các run. `model_source` mặc định là `transformer_cfg["base_model"]`.
- [ ] **Step 4:** `pytest tests/test_dl_train.py -v`. Expected: PASS. Sau đó `pytest -q` pass toàn bộ.
- [ ] **Step 5:** Commit `feat(dl): PhoBERT fine-tuning with class weights, multi-seed selection, temperature scaling`.

### Task 6: Đánh giá PhoBERT và kiểm định ý nghĩa

**Files:**
- Modify: `src/evaluate.py` (`run_evaluation`), thêm hàm mới
- Test: `tests/test_evaluate.py` (mới)

**Interfaces:**
- Consumes: `load_transformer_pipeline`, `PHOBERT_PREPROCESSING_CONFIG`.
- Produces:
  - `paired_bootstrap_macro_f1(y_true, pred_a, pred_b, n_resamples: int = 1000, seed: int = 42) -> dict` với khoá `delta` (F1(a) − F1(b) trên toàn tập), `ci_low`, `ci_high` (percentile 2.5/97.5), `p_value` (tỉ lệ resample có delta ≤ 0), `n_resamples`.
  - `run_evaluation` thêm ứng viên `("phobert", "PhoBERT-base-v2")` khi `models_dir/"phobert"/"metadata.json"` tồn tại **và** `importlib.util.find_spec("torch")` khác None. Ứng viên này dùng `preprocess_texts(..., metadata["preprocessing_config"])` của riêng nó. Ghi `reports/error_analysis_phobert.csv` (dùng `generate_error_analysis`), `reports/significance.json` (`{"phobert_vs_svm": {...}}`) và trường `device` trong `latency`. Lỗi nạp PhoBERT thì `logger.warning` và bỏ qua, không raise.

- [ ] **Step 1: Viết test fail**

```python
def test_bootstrap_identical_predictions_zero_delta():
    y = np.array([0, 1, 2] * 20)
    r = paired_bootstrap_macro_f1(y, y, y)
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0

def test_bootstrap_better_model_positive_delta():
    y = np.array([0, 1, 2] * 50); worse = y.copy(); worse[::3] = (worse[::3] + 1) % 3
    r = paired_bootstrap_macro_f1(y, y, worse)
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["p_value"] < 0.05

def test_bootstrap_is_deterministic():
    y = np.array([0, 1, 2] * 20); p = np.roll(y, 1)
    assert paired_bootstrap_macro_f1(y, y, p) == paired_bootstrap_macro_f1(y, y, p)
```

- [ ] **Step 2:** `pytest tests/test_evaluate.py -v`. Expected: FAIL.
- [ ] **Step 3:** Hiện thực bootstrap (vector hoá chỉ số bằng `np.random.default_rng(seed).integers`) và nhánh `phobert` trong `run_evaluation`. Đưa `"phobert"` vào thứ tự model sau `svm`. Winner ML (`metadata.json`) và `error_analysis.csv` giữ nguyên.
- [ ] **Step 4:** `pytest -q`. Expected: PASS, kể cả `test_predict_module_imports_without_torch`.
- [ ] **Step 5:** Commit `feat(evaluate): evaluate PhoBERT candidate with paired bootstrap significance`.

### Task 7: Streamlit — chọn mô hình và fallback

**Files:**
- Modify: `app/streamlit_app.py` (`load_*`, `run_live_prediction`, `render_demo_page`, `main`, footer)
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: `load_model_artifacts` với thư mục (Task 4).
- Produces:
  - `load_phobert_model(base_dir=None) -> tuple[object | None, dict | None, str | None]`: không raise. Thiếu thư mục, thiếu torch (`find_spec`) hoặc `SegmenterUnavailableError` thì trả về `(None, None, <thông báo tiếng Việt>)`.
  - `get_cached_phobert_model(mtime: float)` bọc bằng `st.cache_resource`; mtime lấy từ `models/phobert/metadata.json`.
  - `choose_default_model_key(svm_meta: dict | None, phobert_meta: dict | None) -> str`: trả `"phobert"` nếu `phobert_meta["validation_metrics"]["val_macro_f1"] > svm_meta["validation_metrics"]["val_macro_f1"]`, ngược lại `"svm"`; `phobert_meta is None` thì trả `"svm"`.
  - `run_live_prediction`: chỉ tính `contributions` khi pipeline có `named_steps` (sklearn); transformer thì `contributions = []`.
  - `PHOBERT_PROB_NOTE = "Xác suất đã hiệu chỉnh nhiệt độ (temperature scaling) trên tập validation."`, hiển thị khi model đang chọn là PhoBERT.
  - UI: `st.radio("Mô hình", ...)` (key `model_choice`) chỉ hiện khi PhoBERT nạp được. Nếu PhoBERT lỗi thì `st.info` một dòng chứa thông báo lỗi và dùng SVM. Footer đổi thành "TF-IDF + ML truyền thống & PhoBERT (UIT-VSFC)".

- [ ] **Step 1: Viết test fail**

```python
def test_load_phobert_missing_returns_error(tmp_path):
    pipe, meta, err = streamlit_app.load_phobert_model(tmp_path)
    assert pipe is None and meta is None and err

def test_choose_default_model_key():
    svm = {"validation_metrics": {"val_macro_f1": 0.775}}
    assert streamlit_app.choose_default_model_key(svm, None) == "svm"
    assert streamlit_app.choose_default_model_key(svm, {"validation_metrics": {"val_macro_f1": 0.80}}) == "phobert"
    assert streamlit_app.choose_default_model_key(svm, {"validation_metrics": {"val_macro_f1": 0.70}}) == "svm"

def test_live_prediction_transformer_has_probabilities_no_tfidf(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pipe, meta = load_transformer_pipeline(build_tiny_transformer_artifact(tmp_path), segmenter=FakeSegmenter())
    res = streamlit_app.run_live_prediction("Giảng viên dạy hay", pipe, meta)
    assert res["score_display"]["is_probability"] and res["contributions"] == []
```

Test AppTest hiện có (`test_apptest_vietsense_single_page_demo_renders_cleanly`) phải vẫn pass khi không có `models/phobert/`. Thêm assert: không có exception và không có radio `model_choice`.

- [ ] **Step 2:** `pytest tests/test_streamlit_app.py -v`. Expected: FAIL.
- [ ] **Step 3:** Hiện thực. Checkbox "So sánh cả 3 mô hình ML" giữ nguyên.
- [ ] **Step 4:** `pytest -q`. Expected: PASS. Thêm kiểm tra thủ công: `streamlit run app/streamlit_app.py`, đổi radio, nhập câu nhiều dòng, xác nhận không lỗi.
- [ ] **Step 5:** Commit `feat(app): PhoBERT model selector with graceful SVM fallback`.

### Task 8: Chạy huấn luyện thật, đánh giá, cập nhật docs

**Files:**
- Modify: `README.md`, `docs/01-overview-and-architecture.md`, `docs/03-evaluation-and-deployment.md`, `docs/04-deep-learning-phobert.md` (trạng thái và kết quả)
- Generated (commit): `models/phobert/metadata.json`, `reports/metrics.csv`, `reports/evaluation_summary.json`, `reports/experiments.csv`, `reports/significance.json`, `reports/error_analysis_phobert.csv`

- [ ] **Step 1:** `.venv/Scripts/python.exe -m src.dl.train_transformer --config configs/config.yaml` (chạy nền; ước tính dưới 1 giờ trên RTX 4060). Expected: log 6 run, `models/phobert/metadata.json` có `selected` DL01/DL02. Nếu OOM: giảm `train_batch_size` xuống 16, ghi vào config và commit message.
- [ ] **Step 2:** `.venv/Scripts/python.exe -m src.evaluate --config configs/config.yaml`. Expected: `metrics.csv` có 4 dòng gồm `phobert`; có `significance.json`.
- [ ] **Step 3:** `.venv/Scripts/python.exe -m src.predict --model models/phobert --text "Phòng học hơi nóng nhưng thầy giảng khá ổn." --json`. Expected: JSON có `score_type: "probability"`.
- [ ] **Step 4:** Cập nhật docs:
  - README: kiến trúc 2 nhánh, cài `requirements-dl.txt` + Java + tải VnCoreNLP, các lệnh train/predict, bảng kết quả **copy từ `metrics.csv`**.
  - 01: thay câu "không dùng Deep Learning" bằng câu trong blockquote đầu spec 04.
  - 03: checklist thêm mục DL.
  - 04: đổi trạng thái, thêm bảng mean ± std từ `dl_seeds.csv` và kết quả bootstrap.
- [ ] **Step 5:** `pytest -q`. Expected: PASS.
- [ ] **Step 6:** Commit `docs: report PhoBERT results and update architecture docs`.
