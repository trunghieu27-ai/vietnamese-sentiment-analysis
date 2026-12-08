"""Rule-based clause splitting and per-topic grouping (stub pipeline, no torch)."""

from __future__ import annotations

import numpy as np
import pytest

from src.aspects import analyze_aspects, keyword_topics, split_clauses

TOPIC_WORDS = {0: ("thầy", "cô", "giảng viên"), 1: ("môn", "giáo trình", "bài tập"), 2: ("phòng", "máy chiếu", "cơ sở vật chất")}
POS = ("hay", "nhiệt tình", "tốt", "mát", "đầy đủ", "dễ hiểu")
NEG = ("kém", "nóng", "chán", "hỏng", "mệt", "nhanh quá")


class StubPipeline:
    """Keyword stand-in for the PhoBERT pipeline (sentiment + topic probabilities)."""

    has_topic = True

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def predict_proba(self, texts):
        self.calls.append(list(texts))
        out = np.full((len(texts), 3), 0.1)
        for i, t in enumerate(texts):
            pos = sum(w in t for w in POS)
            neg = sum(w in t for w in NEG)
            out[i, 2 if pos > neg else 0 if neg > pos else 1] = 0.8
        return out / out.sum(1, keepdims=True)

    def predict_topic_proba(self, texts):
        out = np.full((len(texts), 4), 0.05)
        for i, t in enumerate(texts):
            hits = [k for k, ws in TOPIC_WORDS.items() if any(w in t for w in ws)]
            out[i, hits[0] if hits else 3] = 0.85
        return out / out.sum(1, keepdims=True)


def _pairs(aspects):
    return [(a["topic_id"], a["sentiment_id"]) for a in aspects]


def test_split_on_nhung_and_keeps_connective() -> None:
    assert split_clauses("giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém") == [
        "giảng viên dạy rất nhiệt tình",
        "nhưng cơ sở vật chất kém",
    ]


def test_split_on_sentences_commas_and_tuy_nhien() -> None:
    assert split_clauses("phòng máy chạy tốt . thầy hướng dẫn rất kỹ .") == ["phòng máy chạy tốt", "thầy hướng dẫn rất kỹ"]
    assert split_clauses("bài tập hay , tuy nhiên thầy chưa hướng dẫn nhiều .") == [
        "bài tập hay",
        "tuy nhiên thầy chưa hướng dẫn nhiều",
    ]


def test_con_meaning_still_does_not_split() -> None:
    assert split_clauses("phòng học còn bụi và nóng .") == ["phòng học còn bụi và nóng"]


def test_no_empty_fragments_and_short_fragments_merge() -> None:
    assert split_clauses("nhưng , thầy dạy hay , ok .") == ["nhưng thầy dạy hay , ok"]
    assert split_clauses(" . , ") == []
    assert all(c.strip() for c in split_clauses("thầy dạy hay , , phòng nóng ."))


def test_user_example_gives_two_aspects() -> None:
    aspects = analyze_aspects("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém", StubPipeline(), None)
    assert _pairs(aspects) == [(0, 2), (2, 0)]
    assert aspects[0]["topic_vi"] == "Giảng viên" and aspects[1]["sentiment_vi"] == "Tiêu cực"
    assert "cơ sở vật chất" in aspects[1]["text"]


def test_implicit_topic_clause_inherits_previous_topic() -> None:
    aspects = analyze_aspects("thầy dạy hay , nhiệt tình nhưng phòng nóng quá , ngồi học rất mệt .", StubPipeline(), None)
    assert _pairs(aspects) == [(0, 2), (2, 0)]
    assert "mệt" in aspects[1]["text"]


def test_single_topic_sentence_uses_whole_sentence_prediction() -> None:
    stub = StubPipeline()
    aspects = analyze_aspects("thầy giảng hơi nhanh nhưng rất nhiệt tình .", stub, None)
    assert len(aspects) == 1
    assert aspects[0]["topic_id"] == 0
    assert aspects[0]["text"] == "thầy giảng hơi nhanh nhưng rất nhiệt tình ."
    assert ["thầy giảng hơi nhanh nhưng rất nhiệt tình ."] in stub.calls


def test_three_topics() -> None:
    aspects = analyze_aspects("môn học nặng , thầy dạy hay , phòng thì nóng .", StubPipeline(), None)
    assert [a["topic_id"] for a in aspects] == [1, 0, 2]


def test_split_on_period_without_following_space() -> None:
    assert split_clauses("thầy dạy hay.phòng học thì nóng") == ["thầy dạy hay", "phòng học thì nóng"]


def test_decimal_point_is_not_a_sentence_break() -> None:
    assert split_clauses("điểm trung bình 8.5 nhưng thầy chấm hơi khắt khe") == [
        "điểm trung bình 8.5",
        "nhưng thầy chấm hơi khắt khe",
    ]


def test_non_facility_compounds_do_not_count_as_facility() -> None:
    for phrase in ("xem bảng điểm", "dùng mạng xã hội", "bàn bạc với nhóm", "vượt đèn đỏ"):
        assert 2 not in keyword_topics(phrase), phrase
    assert 2 in keyword_topics("bảng trong lớp bị mờ")
    assert 2 in keyword_topics("mạng trong trường yếu")


def test_phong_dao_tao_with_other_facility_word_keeps_facility() -> None:
    hits = keyword_topics("phòng đào tạo trả lời chậm và máy chiếu hỏng")
    assert {2, 3} <= hits


def test_multiword_keywords_tolerate_wrong_diacritics() -> None:
    assert 2 in keyword_topics("nhưng cở sở vật chất kém")
    assert 2 in keyword_topics("may chieu hong hoai")
    assert 0 in keyword_topics("giang vien nhiet tinh")


def test_single_syllable_keywords_still_need_exact_diacritics() -> None:
    hits = keyword_topics("lớp có nhiều bạn vui")  # 'có' is not 'cô', 'bạn' is not 'bàn'
    assert 0 not in hits and 2 not in hits


def test_typo_example_from_app_gives_two_aspects() -> None:
    clauses = split_clauses("trong trường thì không ai bằng thầy nhưng cở sở vật chất kém")
    assert [keyword_topics(c) for c in clauses] == [{0}, {2}]


def test_each_aspect_carries_its_own_sentiment_probabilities() -> None:
    for text in ("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém", "thầy dạy hay"):
        for a in analyze_aspects(text, StubPipeline(), None):
            probs = a["probabilities"]
            assert set(probs) == {"Negative", "Neutral", "Positive"}
            assert abs(sum(probs.values()) - 1.0) < 1e-6
            assert max(probs, key=probs.get) == a["sentiment"]
            assert probs[a["sentiment"]] == pytest.approx(a["confidence"])


class SvmStub:
    """Decision-score model (no predict_proba), like a TF-IDF + LinearSVC pipeline."""

    def decision_function(self, texts):
        return np.log(StubPipeline().predict_proba(texts)) * 2.0


class TopicSvmStub:
    def decision_function(self, texts):
        return np.log(StubPipeline().predict_topic_proba(texts))


def test_decision_score_model_gives_per_topic_scores_not_probabilities() -> None:
    aspects = analyze_aspects(
        "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém", SvmStub(), None, topic_model=TopicSvmStub()
    )
    assert _pairs(aspects) == [(0, 2), (2, 0)]
    for a in aspects:
        assert a["score_type"] == "decision_score"
        assert a["confidence"] is None and "probabilities" not in a
        assert set(a["scores"]) == {"Negative", "Neutral", "Positive"}
        assert max(a["scores"], key=a["scores"].get) == a["sentiment"]


def test_decision_score_model_single_topic() -> None:
    aspects = analyze_aspects("thầy dạy hay", SvmStub(), None, topic_model=TopicSvmStub())
    assert len(aspects) == 1 and aspects[0]["topic_id"] == 0 and aspects[0]["score_type"] == "decision_score"


def test_probability_model_reports_probability_score_type() -> None:
    aspects = analyze_aspects("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém", StubPipeline(), None)
    assert all(a["score_type"] == "probability" for a in aspects)
