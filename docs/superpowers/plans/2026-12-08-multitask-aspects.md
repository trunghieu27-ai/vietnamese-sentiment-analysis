# Multi-task PhoBERT + Facility Data + Multi-topic Splitting — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** One fine-tuned PhoBERT with sentiment + topic heads; 150 facility train sentences; rule-based clause splitting that returns sentiment per topic.

**Architecture:**
- **Model.** `RobertaForMultiTask` (a `RobertaPreTrainedModel` subclass) carries two classification heads.
- **Training.** `src/dl/train_multitask.py` trains it with a validation-only gate and writes `models/phobert_mt`.
- **Pipeline.** `TransformerSentimentPipeline` exposes topic for both the multi-task model and the legacy option-D head.
- **Splitting.** `src/aspects.py` splits clauses and groups them by topic.
- **Integration.** `predict` / `evaluate` / app surface per-topic results.

**Tech Stack:** torch, transformers, scikit-learn, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-multitask-aspects-design.md`

## Global Constraints

- **Labels.**
  - Sentiment ids `0 Negative, 1 Neutral, 2 Positive`.
  - Topic ids `0 lecturer, 1 training_program, 2 facility, 3 others`.
  - Vietnamese topic names come from `src.dl.topic_head.TOPIC_LABELS_VI`.
- **Gate (fixed before training).**
  - A config is eligible iff its mean sentiment val Macro-F1 over seeds is ≥ 0.8706.
  - Among eligible configs, take the highest mean topic val Macro-F1. Within it, take the seed with the highest (sent+topic)/2 val Macro-F1.
  - Promote to `models/phobert` only if a config is eligible.
- **No test data in selection.** The test set, the probe CSVs and `multi_topic_eval.csv` are never used for selection or tuning.
- **Sentence-level sentiment unchanged.** Single-group sentences return the whole-sentence prediction.
- **Optional topic.** Topic/aspect failure never breaks sentiment prediction.
- **Imports.** No torch import outside `src/dl/`; `src/aspects.py` imports no torch.
- **Language.** User-facing strings are in Vietnamese.

## Review Focus

1. **"còn" meaning "still".** "phòng học còn bụi" must not split.
2. **Topic-less clause.** A clause with no topic keyword inherits the previous clause's topic. A first clause with no keyword uses the model's topic.
3. **Empty fragments after splitting.** Leading connectives and trailing punctuation leave fragments that must be dropped.
4. **Fallback when there is no topic.** With a legacy model without topic, `aspects` is absent and the app is unchanged.
5. **Gate math.** When no config is eligible, nothing is promoted and the report says so.

---

### Task 1: Multi-task model class + pipeline support
**Files:** Create `src/dl/multitask.py`; modify `src/dl/predictor.py`; test `tests/test_dl_multitask.py`; fixture in `tests/dl_fixtures.py`.

- **`RobertaForMultiTask(config)`.**
  - `config.num_labels=3`, `config.num_topic_labels=4`.
  - Two `RobertaClassificationHead`-style heads: `classifier` and `topic_classifier`.
  - `forward(..., output_hidden_states=False)` returns `MultiTaskOutput(logits, topic_logits, hidden_states)`.
  - `save_pretrained` / `from_pretrained` work.
- **Pipeline changes.**
  - `forward()` additionally caches `topic_logits` when the model returns them.
  - `has_topic` property.
  - `topic_temperature`.
  - `predict_topic_proba` prefers the multitask topic logits, calibrated with `topic_temperature`, over the legacy head.
- **Loading.** `load_transformer_pipeline` uses `RobertaForMultiTask.from_pretrained` when `metadata["architecture"] == "multitask"`, and then skips the legacy topic head.
- **Fixture.** `build_tiny_multitask_artifact(tmp_path)`.
- **Tests.**
  - Save/load roundtrip gives equal logits.
  - `has_topic` is true.
  - `predict_topic_proba` has shape (n, 4) and sums to 1.
  - Temperature changes the topic probabilities but not the argmax.
  - Sentiment logits equal the `model(...).logits`.
  - A legacy single-head artifact still works with `has_topic` False.

### Task 2: Multi-task training
**Files:** Create `src/dl/train_multitask.py`; modify `src/dl/train_transformer.py` (`load_segmented_splits` carries `topic` and invalidates caches without it); `configs/config.yaml` (`transformer.multitask`: `output_dir: models/phobert_mt`, `topic_class_weight: [null, balanced]`, `sentiment_gate: 0.8706`, add `data/augment/facility_train.csv` to `augment_train_files`); test `tests/test_dl_train_multitask.py`.

- **`run_multitask_training(config_path, *, segmenter=None, model_source=None, seeds=None, max_epochs=None) -> dict`.**
  - Training loop mirrors `train_one_run`: loss = CE(sent) + CE(topic, optional balanced weights).
  - Early stopping uses mean val Macro-F1.
  - Gate and selection follow Global Constraints.
  - Fits `fit_temperature` for each head.
  - Saves to `multitask.output_dir` with metadata `architecture: "multitask"`, `topic_temperature`, `topic_label_mapping`, `gate {threshold, eligible_configs, promoted_eligible}`, and the seed summary.
  - Trains and saves the SVM topic baseline (`models/candidates/svm_topic_baseline.joblib`) on the same augmented train.
  - Writes the run report and appends `experiments.csv`.
  - CLI `python -m src.dl.train_multitask`.
- **Test.** A tiny smoke run (FakeSegmenter, `model_source` = tiny multitask dir, 1 epoch, 2 seeds, `gate=0` and `gate=1.1`): the artifact exists and `gate.promoted_eligible` follows the threshold.
- **Promotion is a separate CLI flag:** `--promote` copies `models/phobert` → `models/phobert_v2` (if absent) and then `phobert_mt` → `models/phobert`, only when eligible. Tested with tmp dirs.

### Task 3: Clause splitting and aspect grouping
**Files:** Create `src/aspects.py`; test `tests/test_aspects.py`.

- **`split_clauses(text: str) -> list[str]`.**
  - Splits on `.`/`;`/`!`/`?` boundaries and commas.
  - Also splits before `nhưng (mà)`, `tuy nhiên`, `song` (after a comma), `còn` (only right after a comma), `mặc dù`/`dù`/`tuy` at clause start, and `và` only after a comma.
  - Strips the connective? No: it keeps the connective in the clause text.
  - Drops empty or punctuation-only fragments.
  - Merges fragments of fewer than 2 words into the previous one.
- **`TOPIC_KEYWORDS: dict[int, tuple[str,...]]`.** A small a-priori lexicon (lecturer: thầy, cô, giảng viên, gv, giáo viên…; curriculum: môn, chương trình, giáo trình, bài tập, đề thi, tín chỉ, slide, tài liệu…; facility: phòng, máy chiếu, máy lạnh, điều hòa, quạt, wifi, mạng, bàn ghế, thư viện, ổ cắm, loa, micro, bảng, thiết bị, cơ sở vật chất…).
- **`analyze_aspects(text, pipeline, prep_config) -> list[dict]`.**
  1. Preprocess the text, then split it into clauses.
  2. Run one batched `predict_topic_proba` and `predict_proba` over the clauses.
  3. A clause with no keyword takes the previous clause's topic. The first clause, or a clause with keyword hits, takes the model's argmax restricted to the keyword-hit topics when hits exist.
  4. Group clauses by topic in order of first appearance.
  5. If there is a single group, return one aspect built from the whole-sentence prediction.
  6. Otherwise, predict sentiment and topic confidence on each group's joined text.
- **Tests (stub pipeline with keyword-based fake probs).**
  - The user's example gives 2 aspects with the correct topic order.
  - "phòng học còn bụi và nóng" → 1 clause.
  - The implicit-topic inheritance case.
  - Leading/trailing connective → no empty clause.
  - Single-topic sentence → exactly the whole-sentence sentiment.
  - Three topics.

### Task 4: Evaluation for aspects and probes
**Files:** Create `src/dl/aspect_eval.py`; modify `src/dl/probe.py` (topic columns when the CSV has `topic` and the pipeline `has_topic`); tests `tests/test_aspect_eval.py`, extend `tests/test_dl_probe.py`.

- **`parse_aspects("0:2;2:0") -> list[tuple[int,int]]`.**
- **`score_aspects(gold: list[list[tuple]], pred: list[list[tuple]]) -> dict`.** Returns `topic_p/r/f1` and `pair_p/r/f1` (micro over sets), `exact_match`, and `n`.
- **`run_aspect_eval(csv, pipeline, prep_config) -> dict`.** Compares `analyze_aspects` with the baseline `[(sentence topic, sentence sentiment)]`.
- **CLI** writes `reports/aspect_eval.json` and `reports/aspect_eval.csv`.
- **Tests.** Metric math on hand-made cases; the CLI with a stub.

### Task 5: Integration (predict, evaluate, app)
**Files:** Modify `src/predict.py`, `src/evaluate.py`, `app/streamlit_app.py`; tests in the corresponding files.

- **`predict_comment`.**
  - Topic fields are gated on `getattr(pipeline, "has_topic", False)`.
  - Adds `aspects` from `analyze_aspects`, guarded.
  - The CLI prints a line `Theo chủ đề: Giảng viên → Tích cực; Cơ sở vật chất → Tiêu cực`.
- **`evaluate_topic`.**
  - Gated on `has_topic`.
  - Row key `phobert_topic`, with the name taken from the metadata.
- **App.** `build_aspects_html(result)` renders one row per aspect (topic, sentiment colour chip, clause text). It replaces the single-topic bars when there are 2+ aspects and keeps the topic bars otherwise.
- **Hint.** The SVM-mode hint depends on `has_topic`.

### Task 6: Train, evaluate, promote, document
- **Commands.**
  - `HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 .venv/Scripts/python -m src.dl.train_multitask --config configs/config.yaml`
  - then `--promote` if eligible;
  - then `src.evaluate`, `src.dl.probe` (negated-praise + facility), `src.dl.aspect_eval`.
- **Documentation.** Doc 04 §15, README, CLAUDE.md. Cover limits: data written by Claude, small eval sets, and the rule-based splitter.
