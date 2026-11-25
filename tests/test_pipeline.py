"""Unit tests for the TF-IDF + classifier scikit-learn Pipeline."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_extraction import build_tfidf_vectorizer
from src.preprocessing import preprocess_text

SYNTHETIC_TRAIN_DATA: list[tuple[str, int]] = [
    # Class 0: Negative
    ("Giảng viên dạy quá nhanh và khó hiểu, bài tập lại nhiều.", 0),
    ("Phòng học nóng bức, máy chiếu bị mờ không nhìn rõ chữ.", 0),
    ("Thái độ giảng viên thiếu nhiệt tình, không giải đáp thắc mắc.", 0),
    ("Tài liệu môn học cũ kỹ, nội dung khô khan và nhàm chán.", 0),
    ("Âm thanh giảng đường rất tệ, ngồi phía sau không nghe gì.", 0),
    ("Chấm điểm thiếu công bằng và không có phản hồi rõ ràng.", 0),
    # Class 1: Neutral
    ("Môn học bám sát đề cương, thời lượng giảng dạy bình thường.", 1),
    ("Giảng viên dạy đúng giờ, nội dung ở mức cơ bản.", 1),
    ("Tài liệu được gửi qua hệ thống học tập trực tuyến mỗi tuần.", 1),
    ("Cơ sở vật chất đáp ứng đủ nhu cầu học tập thông thường.", 1),
    ("Nội dung môn học không quá khó cũng không quá dễ.", 1),
    ("Kiểm tra giữa kỳ gồm các câu hỏi trắc nghiệm theo giáo trình.", 1),
    # Class 2: Positive
    ("Giảng viên dạy rất dễ hiểu, nhiệt tình và tận tâm với sinh viên.", 2),
    ("Bài giảng sinh động, nhiều ví dụ thực tế rất bổ ích.", 2),
    ("Cô giáo giảng bài truyền cảm hứng và luôn hỗ trợ nhiệt tình.", 2),
    ("Phòng thực hành sạch sẽ, máy tính cấu hình mạnh và chạy mượt.", 2),
    ("Môn học cực kỳ thú vị, giúp em tiếp thu nhiều kiến thức mới.", 2),
    ("Thầy luôn lắng nghe ý kiến sinh viên và giải thích rất kỹ.", 2),
]

SYNTHETIC_VAL_DATA: list[tuple[str, int]] = [
    ("Bài giảng khó hiểu quá, micro bị rè liên tục zzzuniquetokenneg.", 0),
    ("Lịch học theo đúng kế hoạch đã thông báo zzzuniquetokenneu.", 1),
    ("Thầy dạy rất hay và dễ hiểu, rất tuyệt vời zzzuniquetokenpos.", 2),
]

TFIDF_TEST_CONFIG: dict[str, object] = {
    "analyzer": "word",
    "ngram_range": [1, 2],
    "min_df": 1,
    "max_df": 0.98,
    "sublinear_tf": True,
    "norm": "l2",
    "token_pattern": r"(?u)\b\w+\b",
}


def _prepare_splits() -> tuple[list[str], list[int], list[str], list[int]]:
    x_train = [preprocess_text(text) for text, _ in SYNTHETIC_TRAIN_DATA]
    y_train = [label for _, label in SYNTHETIC_TRAIN_DATA]
    x_val = [preprocess_text(text) for text, _ in SYNTHETIC_VAL_DATA]
    y_val = [label for _, label in SYNTHETIC_VAL_DATA]
    return x_train, y_train, x_val, y_val


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: MultinomialNB(alpha=0.5),
        lambda: LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
        lambda: LinearSVC(C=1.0, class_weight="balanced", random_state=42),
    ],
    ids=["MultinomialNB", "LogisticRegression", "LinearSVC"],
)
def test_pipeline_fit_predict_no_leakage_and_sparse(model_factory) -> None:
    """Verify fit/predict, valid label set {0,1,2}, sparse matrix output, and no val token leakage."""
    x_train, y_train, x_val, _ = _prepare_splits()

    pipe = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(TFIDF_TEST_CONFIG)),
            ("clf", model_factory()),
        ]
    )
    pipe.fit(x_train, y_train)

    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert len(vocab) > 0
    for val_only_token in ("zzzuniquetokenneg", "zzzuniquetokenneu", "zzzuniquetokenpos"):
        assert val_only_token not in vocab

    transformed_train = pipe.named_steps["tfidf"].transform(x_train)
    transformed_val = pipe.named_steps["tfidf"].transform(x_val)
    assert sp.issparse(transformed_train)
    assert sp.issparse(transformed_val)

    preds = pipe.predict(x_val)
    assert len(preds) == len(x_val)
    assert set(int(p) for p in preds).issubset({0, 1, 2})


@pytest.mark.parametrize(
    "model_factory,score_attr",
    [
        (lambda: MultinomialNB(alpha=1.0), "predict_proba"),
        (lambda: LogisticRegression(max_iter=1000, C=1.0, random_state=42), "predict_proba"),
        (lambda: LinearSVC(C=1.0, random_state=42), "decision_function"),
    ],
    ids=["MultinomialNB", "LogisticRegression", "LinearSVC"],
)
def test_pipeline_joblib_roundtrip_consistency(tmp_path, model_factory, score_attr: str) -> None:
    """Verify saving and reloading a pipeline with joblib preserves predictions and scores."""
    x_train, y_train, x_val, _ = _prepare_splits()

    pipe = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(TFIDF_TEST_CONFIG)),
            ("clf", model_factory()),
        ]
    )
    pipe.fit(x_train, y_train)

    expected_preds = pipe.predict(x_val)
    expected_scores = getattr(pipe, score_attr)(x_val)

    model_file = tmp_path / "sentiment_pipeline.joblib"
    joblib.dump(pipe, model_file)
    reloaded_pipe = joblib.load(model_file)

    actual_preds = reloaded_pipe.predict(x_val)
    actual_scores = getattr(reloaded_pipe, score_attr)(x_val)

    np.testing.assert_array_equal(actual_preds, expected_preds)
    np.testing.assert_allclose(actual_scores, expected_scores, rtol=1e-7, atol=1e-9)
