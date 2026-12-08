"""Per-topic sentiment for comments that mention several topics (rule-based clause splitting).

Design: docs/superpowers/specs/2026-12-08-multitask-aspects-design.md. No torch import: works with
any pipeline exposing ``predict_proba`` (3 sentiments) and ``predict_topic_proba`` (4 topics).

Steps: split into clauses → topic per clause (model probabilities restricted to topics whose
keywords occur; a clause with no keyword inherits the previous clause's topic) → group clauses by
topic in order of appearance → sentiment per group. A comment with a single topic group keeps the
whole-sentence prediction, so sentence-level results never change for single-topic comments.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np

from src.preprocessing import LABELS, TOPIC_LABELS, preprocess_from_config

SENTIMENT_VI: dict[int, str] = {0: "Tiêu cực", 1: "Trung lập", 2: "Tích cực"}
TOPIC_VI: dict[int, str] = {0: "Giảng viên", 1: "Chương trình học", 2: "Cơ sở vật chất", 3: "Khác"}

# A-priori lexicon (written from domain knowledge, not tuned on any evaluation set).
TOPIC_KEYWORDS: dict[int, tuple[str, ...]] = {
    0: ("thầy", "cô", "giảng viên", "giáo viên", "gv", "trợ giảng", "giảng dạy", "giảng bài", "bài giảng", "dạy"),
    1: ("môn", "môn học", "học phần", "chương trình", "giáo trình", "tài liệu", "bài tập", "đồ án", "đề thi",
        "kiểm tra", "tín chỉ", "slide", "nội dung", "kiến thức", "bài giảng", "đề cương", "thực hành", "lý thuyết"),
    2: ("phòng", "máy chiếu", "máy lạnh", "điều hòa", "quạt", "wifi", "mạng", "bàn ghế", "bàn", "ghế",
        "thư viện", "ổ cắm", "loa", "micro", "bảng", "màn chiếu", "thiết bị", "trang thiết bị", "cơ sở vật chất",
        "máy tính", "phòng máy", "phòng lab", "giảng đường", "hội trường", "nhà vệ sinh", "thang máy", "đèn"),
    3: ("phòng đào tạo", "lịch học", "lịch thi", "đăng ký", "học phí", "nhà trường", "thủ tục", "học bổng",
        "căng tin", "giữ xe", "bãi xe"),
}
_CONNECTIVE_SPLIT = re.compile(r"\s+(?=(?:nhưng(?:\s+mà)?|tuy\s+nhiên)\b)")
# Sentence punctuation followed by whitespace/end, or glued to a following letter ("hay.phòng");
# a following digit is left alone so decimals like "8.5" survive.
_SENTENCE_SPLIT = re.compile(r"\s*[.;!?]+(?:\s+|$|(?=[^\W\d_]))")
_COMMA_SPLIT = re.compile(r"\s*,\s*")
_ONLY_PUNCT = re.compile(r"^[\W_]*$")
_LEADING_CONNECTIVE_ONLY = re.compile(r"^(?:nhưng(?:\s+mà)?|tuy\s+nhiên|còn|song|và|mặc\s+dù|dù|tuy)$")
MIN_CLAUSE_WORDS = 2


def _keyword_pattern(word: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")


_KEYWORD_PATTERNS = {t: [_keyword_pattern(w) for w in words] for t, words in TOPIC_KEYWORDS.items()}


# Compounds whose head word is a facility keyword but whose meaning is not about facilities.
# Written from general Vietnamese usage, not from the evaluation set.
NON_FACILITY_PHRASES: tuple[str, ...] = (
    "phòng đào tạo", "phòng công tác sinh viên", "bảng điểm", "bảng xếp hạng",
    "bàn bạc", "bàn luận", "bàn giao", "mạng xã hội", "đèn đỏ", "đèn xanh",
)
_NON_FACILITY_PATTERNS = [_keyword_pattern(p) for p in NON_FACILITY_PHRASES]


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics ('cở sở vật chất' -> 'co so vat chat')."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


# Multi-syllable keywords are also matched without diacritics, to tolerate typos like
# "cở sở vật chất". Single syllables are not: 'cô'/'có', 'bàn'/'bạn' would collide.
_LOOSE_KEYWORD_PATTERNS = {
    t: [_keyword_pattern(strip_diacritics(w)) for w in words if len(w.split()) >= 2]
    for t, words in TOPIC_KEYWORDS.items()
}
_LOOSE_NON_FACILITY_PATTERNS = [_keyword_pattern(strip_diacritics(p)) for p in NON_FACILITY_PHRASES]


def _remove(text: str, patterns: list[re.Pattern]) -> str:
    for pat in patterns:
        text = pat.sub(" ", text)
    return text


def keyword_topics(clause: str) -> set[int]:
    """Topics whose keywords occur in ``clause``.

    Facility keywords are matched after removing ``NON_FACILITY_PHRASES`` ("bảng điểm",
    "phòng đào tạo", ...), so those compounds alone do not make a clause about facilities.
    Multi-syllable keywords also match when diacritics are wrong or missing.
    """
    text = clause.lower()
    loose = strip_diacritics(text)
    exact_text = {t: (_remove(text, _NON_FACILITY_PATTERNS) if t == 2 else text) for t in TOPIC_KEYWORDS}
    loose_text = {t: (_remove(loose, _LOOSE_NON_FACILITY_PATTERNS) if t == 2 else loose) for t in TOPIC_KEYWORDS}
    return {
        t
        for t in TOPIC_KEYWORDS
        if any(p.search(exact_text[t]) for p in _KEYWORD_PATTERNS[t])
        or any(p.search(loose_text[t]) for p in _LOOSE_KEYWORD_PATTERNS[t])
    }


def split_clauses(text: str) -> list[str]:
    """Split a (preprocessed) comment into clauses; connectives stay at the start of their clause.

    Splits on sentence punctuation, commas, and before 'nhưng (mà)' / 'tuy nhiên' inside a clause.
    'còn', 'song', 'và' split only when a comma precedes them (handled by the comma split), so
    'phòng học còn bụi' (còn = still) is never split. Empty / punctuation-only pieces are dropped
    and pieces shorter than ``MIN_CLAUSE_WORDS`` are merged into a neighbour.
    """
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text.strip()):
        for part in _COMMA_SPLIT.split(sentence):
            for clause in _CONNECTIVE_SPLIT.split(part):
                clause = clause.strip(" ,.;!?")
                if clause and not _ONLY_PUNCT.match(clause):
                    pieces.append(clause)

    merged: list[str] = []
    pending = ""
    for piece in pieces:
        if pending:
            piece = f"{pending} {piece}"
            pending = ""
        if len(piece.split()) < MIN_CLAUSE_WORDS or _LEADING_CONNECTIVE_ONLY.match(piece):
            if merged:
                merged[-1] = f"{merged[-1]} , {piece}"
            else:
                pending = piece
            continue
        merged.append(piece)
    if pending:
        if merged:
            merged[-1] = f"{merged[-1]} , {pending}"
        else:
            merged.append(pending)
    return merged


def _aspect(topic_id: int, sentiment_scores: np.ndarray, text: str, score_type: str = "probability") -> dict[str, Any]:
    """One aspect. Probabilistic models give ``probabilities`` + ``confidence``; decision-score
    models (LinearSVC) give ``scores`` and ``confidence=None`` - never pseudo-probabilities."""
    sent_id = int(np.argmax(sentiment_scores))
    aspect: dict[str, Any] = {
        "topic_id": int(topic_id),
        "topic": TOPIC_LABELS[int(topic_id)],
        "topic_vi": TOPIC_VI[int(topic_id)],
        "sentiment_id": sent_id,
        "sentiment": LABELS[sent_id],
        "sentiment_vi": SENTIMENT_VI[sent_id],
        "score_type": score_type,
    }
    by_label = {LABELS[i]: float(v) for i, v in enumerate(sentiment_scores)}
    if score_type == "probability":
        aspect["confidence"] = float(np.max(sentiment_scores))
        aspect["probabilities"] = by_label
    else:
        aspect["confidence"] = None
        aspect["scores"] = by_label
    aspect["text"] = text
    return aspect


def _sentiment_scores(pipeline: Any, texts: list[str]) -> tuple[np.ndarray, str]:
    if hasattr(pipeline, "predict_proba"):
        return np.asarray(pipeline.predict_proba(texts)), "probability"
    return np.asarray(pipeline.decision_function(texts)), "decision_score"


def _topic_scores(pipeline: Any, topic_model: Any, texts: list[str]) -> np.ndarray:
    """Topic scores per text; only their argmax / ordering is used, so decision scores work too."""
    if topic_model is not None:
        return np.asarray(topic_model.decision_function(texts))
    return np.asarray(pipeline.predict_topic_proba(texts))


def assign_topics(clauses: list[str], topic_proba: np.ndarray) -> list[int]:
    """Topic per clause: model argmax restricted to keyword-hit topics; no keyword → inherit previous."""
    topics: list[int] = []
    for clause, proba in zip(clauses, topic_proba):
        hits = keyword_topics(clause)
        if hits:
            topics.append(max(hits, key=lambda t: proba[t]))
        elif topics:
            topics.append(topics[-1])
        else:
            topics.append(int(np.argmax(proba)))
    return topics


def analyze_aspects(
    text: str, pipeline: Any, prep_config: dict | None, topic_model: Any | None = None
) -> list[dict[str, Any]]:
    """List of ``{topic_id, topic, topic_vi, sentiment_id, sentiment, sentiment_vi, score_type,
    confidence, probabilities | scores, text}``.

    ``pipeline`` gives sentiment (``predict_proba``, else ``decision_function``). Topics come from
    ``topic_model.decision_function`` when given (TF-IDF + LinearSVC), else from
    ``pipeline.predict_topic_proba`` (PhoBERT). ``text`` of each aspect is the original comment for
    a single-topic comment, otherwise the joined clauses of that topic.
    """
    cleaned = preprocess_from_config(text, prep_config)
    clauses = split_clauses(cleaned)
    if len(clauses) > 1:
        topics = assign_topics(clauses, _topic_scores(pipeline, topic_model, clauses))
    else:
        topics = [0] * len(clauses)
    groups: dict[int, list[str]] = {}
    for clause, topic in zip(clauses, topics):
        groups.setdefault(topic, []).append(clause)

    if len(groups) <= 1:
        sentence_topic = int(np.argmax(_topic_scores(pipeline, topic_model, [cleaned])[0]))
        scores, score_type = _sentiment_scores(pipeline, [cleaned])
        return [_aspect(sentence_topic, scores[0], text, score_type)]

    group_texts = [" , ".join(parts) for parts in groups.values()]
    scores, score_type = _sentiment_scores(pipeline, group_texts)
    return [_aspect(t, scores[i], group_texts[i], score_type) for i, t in enumerate(groups)]
