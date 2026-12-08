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
_SENTENCE_SPLIT = re.compile(r"\s*[.;!?]+(?:\s+|$)")
_COMMA_SPLIT = re.compile(r"\s*,\s*")
_ONLY_PUNCT = re.compile(r"^[\W_]*$")
_LEADING_CONNECTIVE_ONLY = re.compile(r"^(?:nhưng(?:\s+mà)?|tuy\s+nhiên|còn|song|và|mặc\s+dù|dù|tuy)$")
MIN_CLAUSE_WORDS = 2


def _keyword_pattern(word: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")


_KEYWORD_PATTERNS = {t: [_keyword_pattern(w) for w in words] for t, words in TOPIC_KEYWORDS.items()}


def keyword_topics(clause: str) -> set[int]:
    """Topics whose keywords occur in ``clause``; 'phòng đào tạo' counts as Khác, not facility."""
    text = clause.lower()
    hits = {t for t, pats in _KEYWORD_PATTERNS.items() if any(p.search(text) for p in pats)}
    if 3 in hits and re.search(r"(?<!\w)phòng đào tạo(?!\w)", text) and not re.search(
        r"(?<!\w)phòng(?!\s+đào tạo)(?!\w)", text
    ):
        hits.discard(2)
    return hits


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


def _aspect(topic_id: int, sentiment_proba: np.ndarray, text: str) -> dict[str, Any]:
    sent_id = int(np.argmax(sentiment_proba))
    return {
        "topic_id": int(topic_id),
        "topic": TOPIC_LABELS[int(topic_id)],
        "topic_vi": TOPIC_VI[int(topic_id)],
        "sentiment_id": sent_id,
        "sentiment": LABELS[sent_id],
        "sentiment_vi": SENTIMENT_VI[sent_id],
        "confidence": float(np.max(sentiment_proba)),
        "text": text,
    }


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


def analyze_aspects(text: str, pipeline: Any, prep_config: dict | None) -> list[dict[str, Any]]:
    """List of ``{topic_id, topic, topic_vi, sentiment_id, sentiment, sentiment_vi, confidence, text}``.

    ``text`` of each aspect is the original comment for a single-topic comment, otherwise the
    joined clauses of that topic.
    """
    cleaned = preprocess_from_config(text, prep_config)
    clauses = split_clauses(cleaned)
    if len(clauses) > 1:
        topics = assign_topics(clauses, np.asarray(pipeline.predict_topic_proba(clauses)))
    else:
        topics = [0] * len(clauses)
    groups: dict[int, list[str]] = {}
    for clause, topic in zip(clauses, topics):
        groups.setdefault(topic, []).append(clause)

    if len(groups) <= 1:
        sentence_topic = int(np.argmax(pipeline.predict_topic_proba([cleaned])[0]))
        return [_aspect(sentence_topic, pipeline.predict_proba([cleaned])[0], text)]

    group_texts = [" , ".join(parts) for parts in groups.values()]
    sent_proba = pipeline.predict_proba(group_texts)
    return [_aspect(t, sent_proba[i], group_texts[i]) for i, t in enumerate(groups)]
