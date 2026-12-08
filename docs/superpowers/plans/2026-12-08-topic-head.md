# Topic Head on Frozen PhoBERT Encoder — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Predict the UIT-VSFC topic (4 classes) for each comment with a small classifier on top of the frozen encoder of the existing PhoBERT sentiment model. Sentiment and topic come from the same forward pass, and the sentiment model stays untouched.

**Architecture:**
- **Features.** `TransformerSentimentPipeline` gains a cached forward pass that returns sentiment logits and a pooled 768-dim feature in one go.
- **Training.** `src/dl/topic_head.py` trains and selects a `StandardScaler + LogisticRegression` head on those features using validation Macro-F1. It saves the head to `models/phobert_topic/` and pins it to the sentiment weights by sha256.
- **Integration.** `predict_comment`, `evaluate`, the CLI and the Streamlit card surface topic when a matching head exists.
- **Baseline.** A TF-IDF + LinearSVC topic baseline is trained for comparison only.

**Tech Stack:** Python 3.13, torch, transformers, scikit-learn, joblib, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-topic-head-design.md`

## Global Constraints

- **Topic ids and labels.** `0 lecturer`, `1 training_program`, `2 facility`, `3 others` (`src.preprocessing.TOPIC_LABELS`). Vietnamese display: `0 "Giảng viên"`, `1 "Chương trình học"`, `2 "Cơ sở vật chất"`, `3 "Khác"`.
- **Sentiment model is read-only.**
  - Never write into `models/phobert/`.
  - Sentiment logits, predictions and probabilities must be bit-identical to before this change.
- **Head selection grid and rule.**
  - Grid: pooling `{"cls","mean"}` × `C ∈ {0.01, 0.1, 1.0, 10.0}` × `class_weight ∈ {None, "balanced"}`.
  - Select by validation Macro-F1; tie-break by validation facility (id 2) F1, then smaller C.
  - The test set is used only in `src.evaluate`.
- **Training data.** The head trains on train only: raw UIT-VSFC train plus `transformer.augment_train_files`, which already carry a `topic` column.
- **Artifact location.** `models/phobert_topic/` holds `topic_head.joblib` and `metadata.json`; `svm_topic_baseline.joblib` goes to `models/candidates/` (gitignored).
  - Only `models/phobert_topic/metadata.json` is committed.
  - Metadata includes `sentiment_run_id` and `sentiment_weights_sha256` (sha256 of `models/phobert/model.safetensors`).
- **Mismatch handling.** A topic head whose `sentiment_weights_sha256` does not match the current sentiment weights is never applied.
  - Loading logs a warning and continues without topic.
  - Sentiment prediction must keep working.
- **No torch outside `src/dl/`.** No new top-level torch import outside `src/dl/`.
- **Offline tests.** All tests run offline with the tiny fixtures in `tests/dl_fixtures.py`.
- **Language.** User-facing strings are in Vietnamese.

## Review Focus

1. **Mismatched or partial artifacts.** If `models/phobert_topic/` is stale (sentiment retrained) or partially present (metadata without joblib), the app and CLI still give sentiment and show no topic, with no crash.
2. **Shared cache.** `predict`, `predict_proba` and topic calls on the same texts share one forward pass. Calls on different texts must not return stale cached results.
3. **Empty input list.** `predict_topic_proba([])` returns shape `(0, 4)`.
4. **SVM mode in the app.** It shows no topic block and shows a one-line hint instead.
5. **Topic class missing in val.** If a topic class is absent from validation predictions, the metrics use `labels=[0,1,2,3]` with `zero_division=0` and never crash.

---

### Task 1: Shared cached forward pass with pooled features

**Files:**
- Modify: `src/dl/predictor.py`
- Test: `tests/test_dl_predictor.py`

**Interfaces:**
- Produces, on `TransformerSentimentPipeline`:
  - `forward(texts: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]`. Returns `(logits (n,3) float32, {"cls": (n,H), "mean": (n,H)})`.
    - `cls` is `hidden_states[-1][:, 0]`.
    - `mean` is the attention-mask-weighted mean of `hidden_states[-1]`.
    - It calls the model with `output_hidden_states=True` and keeps a 1-entry cache keyed on `tuple(texts)`.
  - `logits(texts)` returns `forward(texts)[0]`.
  - `features(texts, pooling: str) -> np.ndarray`. Raises `ValueError` for an unknown pooling.

- [ ] **Step 1: Write failing tests.**
  - `test_forward_logits_match_plain_model_call`: for the tiny artifact, `pipe.forward(TEXTS)[0]` equals `model(**encode(...)).logits` within 1e-6, and `pipe.predict` is unchanged.
  - `test_features_cls_and_mean_shapes`: both have shape `(n, 32)`; `cls` equals `hidden_states[-1][:,0]`.
  - `test_forward_cache_single_call`: wrap `pipe.model.forward` with a counter; calling `predict`, `predict_proba` and `features(...,"cls")` on the same list gives counter 1, and a different list gives counter 2.
  - `test_features_empty_and_bad_pooling`: `features([], "cls").shape == (0, 32)`; `features(x, "max")` raises `ValueError`.
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_dl_predictor.py -q`
  - Expected: the new tests FAIL (`AttributeError: forward`).
- [ ] **Step 3: Implement `forward` / `features`; reroute `logits` through `forward`.**
  - Compute `mean` in float32.
  - Copy arrays out of the cache only if a caller mutates them (callers here don't, so return the cached arrays).
- [ ] **Step 4: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_dl_predictor.py tests/test_predict.py -q`
  - Expected: PASS.
- [ ] **Step 5: Commit** `feat(dl): cached forward pass exposing pooled encoder features`.

### Task 2: Topic head training, selection, persistence, loading

**Files:**
- Create: `src/dl/topic_head.py`
- Test: `tests/test_dl_topic_head.py`

**Interfaces:**
- Consumes: `TransformerSentimentPipeline.features` (Task 1).
- Produces, in `src/dl/topic_head.py`:
  - **Constants.** `TOPIC_LABELS_VI: dict[int,str]`, `TOPIC_IDS = [0,1,2,3]`, `TOPIC_HEAD_FILENAME = "topic_head.joblib"`.
  - `compute_topic_metrics(y_true, y_pred) -> dict`. Keys: `accuracy`, `macro_f1`, `per_class_f1` (`{"0":..,"3":..}`), `confusion_matrix` (list of lists). Uses `labels=TOPIC_IDS, zero_division=0`.
  - `select_topic_head(features_train: dict[str,np.ndarray], y_train, features_val: dict[str,np.ndarray], y_val, grid: dict | None = None) -> tuple[Pipeline, dict]`.
    - Returns `(fitted sklearn Pipeline(StandardScaler, LogisticRegression(max_iter=2000)), info)`.
    - `info` holds `pooling`, `C`, `class_weight`, `val_macro_f1`, `val_facility_f1` and `grid_results` (a list of row dicts).
    - The grid and tie-break follow Global Constraints.
  - `sha256_file(path) -> str`.
  - `save_topic_head(head, out_dir, metadata) -> None`.
  - `load_topic_head(topic_dir, sentiment_dir) -> tuple[Pipeline, dict] | None`.
    - Returns `None` (with `logger.warning`) when the directory, joblib or metadata is missing, or when the sha256 doesn't match `sentiment_dir/model.safetensors`.
    - Never raises for these cases.

- [ ] **Step 1: Write failing tests.**
  - `test_select_topic_head_picks_informative_pooling`: synthetic features where `"mean"` separates 4 classes and `"cls"` is noise give `info["pooling"] == "mean"` and `val_macro_f1 > 0.9`.
  - `test_select_tie_breaks_on_facility_then_small_C`: craft a case where all configs tie and assert `C == 0.01`.
  - `test_compute_topic_metrics_missing_class`: when `y_pred` never predicts class 3, the result has no error and `per_class_f1["3"] == 0.0`.
  - `test_save_load_roundtrip_and_hash_guard`: save with the right sha → load returns a head; change the bytes of the fake `model.safetensors` → load returns `None`.
  - `test_load_missing_parts_returns_none`: metadata only, no joblib → `None`.
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_dl_topic_head.py -q`
  - Expected: FAIL (`ModuleNotFoundError: src.dl.topic_head`).
- [ ] **Step 3: Implement `src/dl/topic_head.py`.**
  - It may import sklearn/numpy only, with no torch, so it is usable from `evaluate`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(dl): topic head selection, metrics and hash-pinned persistence`.

### Task 3: Training entry point (features, head, SVM baseline)

**Files:**
- Create: `src/dl/train_topic.py`
- Modify: `configs/config.yaml` (add `transformer.topic_output_dir: models/phobert_topic`), `.gitignore` (`models/phobert_topic/*`, `!models/phobert_topic/metadata.json`)
- Test: `tests/test_dl_train_topic.py`

**Interfaces:**
- Consumes: Task 1 `features`, Task 2 `select_topic_head` / `save_topic_head` / `sha256_file`, `load_transformer_pipeline`, `load_uit_vsfc`, `load_train_augmentation` / `apply_train_augmentation`, `preprocess_texts`, `build_tfidf_vectorizer`.
- Produces: `run_topic_training(config_path, *, pipeline=None, sentiment_dir=None, splits=None) -> dict`.
  - Returns `{"run_id", "selected": info, "svm_baseline": {"C", "val_macro_f1"}, "output_dir"}`.
  - CLI: `python -m src.dl.train_topic --config configs/config.yaml`.
  - Writes `models/phobert_topic/{topic_head.joblib, metadata.json}`, `models/candidates/svm_topic_baseline.joblib` and `reports/runs/<run_id>_topic/summary.json`.
  - Feature cache: `data/processed/phobert_feat_<split>_<pooling>.npy`, valid only when the sidecar `.json` matches `{sentiment_weights_sha256, n_rows}`.
  - Metadata fields:
    - `model_name: "PhoBERT topic head (frozen encoder)"`
    - `task: "topic"`
    - `label_mapping` (topic)
    - `sentiment_run_id`, `sentiment_weights_sha256`
    - `pooling`, `C`, `class_weight`, `validation_metrics`
    - `preprocessing_version` (the PhoBERT one)
    - `run_id`
  - SVM baseline: `Pipeline(build_tfidf_vectorizer(cfg["tfidf"]), LinearSVC)` on ML-preprocessed text. C is chosen from `search.linear_c` by validation Macro-F1.

- [ ] **Step 1: Write failing test.**
  - `test_run_topic_training_tiny`: build the tiny artifact, then use `FakeSegmenter` and a 4-topic tiny split built from `TINY_SENTENCES`, with topics assigned round-robin.
  - Run with tmp `models`/`reports`/`processed` dirs via a tmp config.
  - Assert:
    - the artifact files exist;
    - the metadata sha equals `sha256_file(tiny/model.safetensors)`;
    - the `models/phobert` directory mtimes and contents are unchanged;
    - a second run reuses the feature cache (no forward calls).
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_dl_train_topic.py -q`
  - Expected: FAIL (module missing).
- [ ] **Step 3: Implement**, plus the config and gitignore edits.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(dl): topic head training CLI with feature cache and SVM baseline`.

### Task 4: Inference integration (pipeline, predict, CLI)

**Files:**
- Modify: `src/dl/predictor.py`, `src/predict.py`
- Test: `tests/test_dl_predictor.py`, `tests/test_predict.py`

**Interfaces:**
- Consumes: Task 2 `load_topic_head`, `TOPIC_LABELS_VI`.
- Produces:
  - `TransformerSentimentPipeline.topic_head` (default `None`) and `topic_metadata`.
  - `predict_topic_proba(texts) -> np.ndarray (n,4)`. Raises `RuntimeError` if there is no head. Uses the cached `forward`.
  - `load_transformer_pipeline(model_dir, segmenter=None, device=None, topic_dir=None)`. The default `topic_dir` is `model_dir.parent / (model_dir.name + "_topic")`, and it attaches via `load_topic_head`.
  - `predict_comment` adds these keys when `getattr(pipeline, "topic_head", None)` is set:
    - `topic_id`
    - `topic` (English label from `TOPIC_LABELS`)
    - `topic_vi`
    - `topic_probabilities` (`{topic_vi: pct float}`)
    - `topic_confidence`
  - Otherwise it adds nothing.
  - `_format_cli_output` prints `Chủ đề: <topic_vi> (<pct>%)` when present.

- [ ] **Step 1: Write failing tests.**
  - `test_load_attaches_topic_head_when_hash_matches`: build the tiny artifact, then train a head on tiny features via `select_topic_head` and save it with the correct sha into `phobert_topic`.
  - `test_load_skips_stale_topic_head`: wrong sha → `pipe.topic_head is None` and sentiment still predicts.
  - `test_predict_comment_includes_topic_fields` and `test_predict_comment_without_topic_unchanged`: the key sets are compared exactly to the previous key set.
  - `test_sentiment_identical_with_and_without_topic_head`: `predict_proba` is equal.
  - `test_cli_prints_topic_line`.
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_dl_predictor.py tests/test_predict.py -q`
  - Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(predict): attach hash-pinned topic head and expose topic in predictions`.

### Task 5: Evaluation of topic on test

**Files:**
- Modify: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: the pipeline with `topic_head` (Task 4), `compute_topic_metrics`, `paired_bootstrap_macro_f1`, and the SVM baseline joblib (Task 3).
- Produces, in `run_evaluation`, when PhoBERT loads with a topic head:
  - `reports/topic_metrics.csv`. Columns: `model_key, model_name, val_macro_f1, test_accuracy, test_macro_f1, test_f1_lecturer, test_f1_training_program, test_f1_facility, test_f1_others`. Rows: `phobert_topic_head`, plus `svm_topic` if the baseline exists.
  - `evaluation_summary["topic"]`, holding each model's validation/test metrics.
  - `significance["topic_head_vs_svm"]`.
  - The return dict gains `topic_metrics_csv`.
- `paired_bootstrap_macro_f1` must accept 4 classes. If it hard-codes 3, add a `num_classes` parameter defaulting to 3, so existing calls stay unchanged.

- [ ] **Step 1: Write failing test.**
  - `test_paired_bootstrap_four_classes` checks that bootstrap works with 4 classes.
  - `test_topic_rows_written`: monkeypatch `load_phobert_candidate` to return a stub pipeline with `topic_head` and `predict_topic_proba`, then assert the CSV rows and summary key. Follow the existing test_evaluate stub pattern.
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_evaluate.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): topic metrics and bootstrap vs TF-IDF SVM topic baseline`.

### Task 6: Streamlit topic display

**Files:**
- Modify: `app/streamlit_app.py`
- Test: `tests/test_streamlit_app.py`

**Interfaces:**
- Consumes: the `predict_comment` topic keys (Task 4).
- Produces:
  - `_render_topic_block(result) -> None`. Rendered under the verdict card when `"topic_vi" in result`: a heading "Chủ đề", the top topic with its %, and 4 bars ordered by `TOPIC_IDS`.
  - In SVM mode it renders the hint "Chọn PhoBERT để xem chủ đề của bình luận."

- [ ] **Step 1: Write failing tests.**
  - `test_app_shows_topic_with_phobert`: a stubbed PhoBERT pipeline returns topic keys; the AppTest markdown contains "Chủ đề" and the topic label.
  - `test_app_svm_shows_topic_hint`.
- [ ] **Step 2: Run.**
  - Command: `.venv/Scripts/python -m pytest tests/test_streamlit_app.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite: `.venv/Scripts/python -m pytest -q`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(app): show predicted topic for PhoBERT`.

### Task 7: Real training, evaluation, docs

**Files:**
- Modify: `README.md`, `docs/04-deep-learning-phobert.md` (new §14 Topic), `CLAUDE.md` (architecture line), `models/phobert_topic/metadata.json`, `reports/*`

- [ ] **Step 1: Train.**
  - Command: `HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.dl.train_topic --config configs/config.yaml`
  - Expected: it prints the selected pooling/C/class_weight and val Macro-F1, and writes the artifacts.
- [ ] **Step 2: Evaluate.**
  - Command: `HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.evaluate --config configs/config.yaml`
  - Expected: `reports/topic_metrics.csv` exists, and the sentiment rows of `reports/metrics.csv` are unchanged for phobert (test_macro_f1 0.841…).
- [ ] **Step 3: Check the example sentence.**
  - Command: `src.predict --model models/phobert --text "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém"`
  - Record the output in the doc. It shows the single-topic limitation that motivates step 2 of the feature.
- [ ] **Step 4: Write docs.**
  - Results table (val/test Macro-F1, per-class F1, vs SVM, with bootstrap CI).
  - Known weaknesses (facility/others).
  - Commands.
- [ ] **Step 5: Run** `.venv/Scripts/python -m pytest -q`, then commit `docs: topic head results`.
