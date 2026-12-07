"""Unit tests for Vietnamese text preprocessing."""

from __future__ import annotations

import pytest

from src.preprocessing import (
    INTENSIFIER_WORDS,
    LABEL_TO_ID,
    LABELS,
    NEGATION_WORDS,
    PREPROCESSING_VERSION,
    TOPIC_LABELS,
    preprocess_from_config,
    preprocess_text,
    preprocess_texts,
)


def test_constants_defined() -> None:
    assert PREPROCESSING_VERSION == "1.0.0"
    assert LABELS == {0: "Negative", 1: "Neutral", 2: "Positive"}
    assert LABEL_TO_ID == {"Negative": 0, "Neutral": 1, "Positive": 2}
    assert TOPIC_LABELS == {
        0: "lecturer",
        1: "training_program",
        2: "facility",
        3: "others",
    }
    assert {"không", "chưa"}.issubset(NEGATION_WORDS)
    assert {"rất", "quá"}.issubset(INTENSIFIER_WORDS)


def test_unicode_nfd_to_nfc_normalization() -> None:
    nfd_text = "tiê\u0301ng viê\u0323t"
    expected = "tiếng việt"
    assert nfd_text != expected
    assert preprocess_text(nfd_text) == expected


def test_whitespace_and_control_character_normalization() -> None:
    raw = "  Giảng   viên\t\tdạy \n\r\n  rất   hay  "
    assert preprocess_text(raw) == "giảng viên dạy rất hay"


def test_lowercase_conversion_and_option() -> None:
    raw = "Giảng Viên Dạy RẤT Tốt"
    assert preprocess_text(raw, lowercase=True) == "giảng viên dạy rất tốt"
    assert preprocess_text(raw, lowercase=False) == "Giảng Viên Dạy RẤT Tốt"


def test_preserves_diacritics_negation_intensifiers_and_punctuation() -> None:
    raw = "Thầy giảng KHÔNG chán, rất hay, chưa thấy lỗi gì! Có điểm danh không?"
    cleaned = preprocess_text(raw)
    assert "không" in cleaned
    assert "chưa" in cleaned
    assert "rất" in cleaned
    assert "!" in cleaned
    assert "?" in cleaned
    assert "thầy" in cleaned
    assert "điểm" in cleaned


def test_idempotency_and_determinism() -> None:
    sample = "  Tiê\u0301ng   Viê\u0323t\t RẤT hay!!!  "
    once = preprocess_text(sample)
    twice = preprocess_text(once)
    assert once == twice == "tiếng việt rất hay!!!"


@pytest.mark.parametrize("bad_input", [None, 123, 45.6, ["text"], {"text": "a"}])
def test_invalid_inputs_raise_value_error(bad_input: object) -> None:
    with pytest.raises(ValueError):
        preprocess_text(bad_input)  # type: ignore[arg-type]


def test_preprocess_from_config_and_batch() -> None:
    cfg = {"unicode": "NFC", "lowercase": True, "word_segmentation": False}
    assert preprocess_from_config("  Rất Tốt! ", cfg) == "rất tốt!"
    assert preprocess_from_config("  Rất Tốt! ", None) == "rất tốt!"

    batch = preprocess_texts(["  Hay quá! ", "Không\ttốt  "], cfg)
    assert batch == ["hay quá!", "không tốt"]

    with pytest.raises(ValueError):
        preprocess_texts("single string")  # type: ignore[arg-type]


def test_positive_negation_idioms_normalized_and_genuine_negations_preserved() -> None:
    # 1. Comparative superiority via negation ("không ai bằng")
    s1 = preprocess_text("Trong trường thì không ai bằng thầy")
    assert "không_ai_bằng" in s1
    assert "rất tốt tuyệt vời" in s1
    assert "thì không" not in s1

    # 2. "số hai thì không ai số một" idiom
    s2 = preprocess_text("Trong trường thầy dạy số hai thì không ai số một!")
    assert "số_một" in s2
    assert "rất tốt tuyệt vời" in s2

    # 3. "không chê vào đâu được" / "không có gì để chê"
    s3 = preprocess_text("Bài giảng của cô không chê vào đâu được")
    assert "không_chê_được" in s3
    assert "rất tốt tuyệt vời" in s3

    # 4. Negated negative traits ("không hề khô khan", "không buồn ngủ")
    s4 = preprocess_text("Thầy giảng bài không hề khô khan và không buồn ngủ")
    assert "không_khô_khan" in s4
    assert "không_buồn_ngủ" in s4
    assert "dễ hiểu thú vị" in s4

    # 5. Idempotency check on idiom-normalized sentences
    assert preprocess_text(s1) == s1
    assert preprocess_text(s2) == s2

    # 6. Genuine negative sentences with "không" / "không ai" MUST keep "không"
    neg1 = preprocess_text("Thầy nói nhỏ quá trong lớp không ai nghe được")
    assert "không ai nghe được" in neg1
    assert "rất tốt" not in neg1

    neg2 = preprocess_text("Hỏi bài thì không trả lời sinh viên")
    assert "thì không trả lời" in neg2
    assert "rất tốt" not in neg2



def test_phobert_config_disables_idioms() -> None:
    """PhoBERT preprocessing normalizes text but never injects idiom anchor tokens."""
    from src.preprocessing import PHOBERT_PREPROCESSING_CONFIG, PHOBERT_PREPROCESSING_VERSION

    assert PHOBERT_PREPROCESSING_VERSION == "phobert-1.0.0"
    assert PHOBERT_PREPROCESSING_CONFIG == {
        "unicode": "NFC",
        "lowercase": True,
        "word_segmentation": False,
        "normalize_idioms": False,
    }
    out = preprocess_from_config("Thầy dạy thì KHÔNG AI BẰNG", PHOBERT_PREPROCESSING_CONFIG)
    assert out == "thầy dạy thì không ai bằng"
