"""Vietnamese text preprocessing utilities for sentiment analysis.

All normalization steps are deterministic, non-neural, and shared identically
between training, evaluation, and inference.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging
import re
import unicodedata

logger = logging.getLogger(__name__)

PREPROCESSING_VERSION = "1.0.0"

# Deep Learning (PhoBERT) branch: word segmentation is performed inside the
# transformer predictor (VnCoreNLP), so it stays disabled here; idiom anchor
# injection is a linear-model workaround and is disabled for transformers.
PHOBERT_PREPROCESSING_VERSION = "phobert-1.0.0"
PHOBERT_PREPROCESSING_CONFIG: dict[str, object] = {
    "unicode": "NFC",
    "lowercase": True,
    "word_segmentation": False,
    "normalize_idioms": False,
}

LABELS: dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

LABEL_TO_ID: dict[str, int] = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}

TOPIC_LABELS: dict[int, str] = {
    0: "lecturer",
    1: "training_program",
    2: "facility",
    3: "others",
}

NEGATION_WORDS: set[str] = {"không", "chưa", "chẳng", "chả", "đừng", "chớ"}
INTENSIFIER_WORDS: set[str] = {"rất", "quá", "lắm", "cực", "siêu", "hơi", "khá"}

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_VALID_UNICODE_FORMS = {"NFC", "NFKC", "NFD", "NFKD"}

# ---------------------------------------------------------------------------
# Vietnamese Idiomatic Positive Negation Patterns (Non-neural rule-based)
# ---------------------------------------------------------------------------
# Group 1: Comparative superiority via negation
# e.g., "thì không ai bằng", "chẳng có ai dạy hay hơn", "không ai sánh kịp", "không có đối thủ"
_IDIOM_NO_ONE_BETTER_RE = re.compile(
    r"\b(?:thì\s+)?(?:không|chẳng|chả)\s+(?:có\s+)?"
    r"(?:ai|người\s+nào|giảng\s+viên\s+nào|thầy\s+nào|cô\s+nào)\s+"
    r"(?:(?:sánh|dạy|giảng|giỏi|tốt|hay|nhiệt\s+tình|tận\s+tâm)\s+)?"
    r"(?:bằng|hơn|qua(?:\s+được)?|kịp)\b",
    re.IGNORECASE,
)

_IDIOM_NO_RIVAL_RE = re.compile(
    r"\b(?:thì\s+)?(?:không|chẳng|chả)\s+có\s+đối\s+thủ\b",
    re.IGNORECASE,
)

# Group 2: "số hai thì không ai / máy nào số một" idiom
# e.g., "thầy dạy số hai thì không ai số một", "macbook thầy số hai thì không có máy nào số một"
_IDIOM_SECOND_TO_NONE_RE = re.compile(
    r"\b(?:đứng\s+)?(?:số|thứ)\s+(?:hai|2)\s+(?:thì\s+)?(?:không|chẳng|chả)\s+"
    r"(?:có\s+)?(?:[^\.,!\?;]{1,30}?)\s+(?:đứng\s+)?(?:số|thứ)\s+(?:một|nhất|1)\b",
    re.IGNORECASE,
)

# Group 3: Negation of criticism ("không có gì để chê", "không chê vào đâu được", "khỏi phải bàn cãi")
_IDIOM_BEYOND_REPROACH_RE = re.compile(
    r"\b(?:thì\s+)?(?:không|chẳng|chả|khỏi)\s+"
    r"(?:có\s+gì\s+(?:để\s+)?|có\s+điểm\s+nào\s+(?:để\s+)?|có\s+chỗ\s+nào\s+(?:để\s+)?|thể\s+|phải\s+|cần\s+)?"
    r"(?:chê|phàn\s+nàn|bàn\s+cãi)(?:\s+vào\s+đâu)?(?:\s+được)?\b",
    re.IGNORECASE,
)

# Group 4: Negation of multi-word negative lecture traits
# e.g., "không hề khô khan", "không bị nhàm chán", "không buồn ngủ", "không khó hiểu"
_IDIOM_NEGATED_NEGATIVE_TRAIT_RE = re.compile(
    r"\b(?:thì\s+)?(?:không|chẳng|chả)\s+(?:hề\s+|bị\s+|hơi\s+|còn\s+|thấy\s+|làm\s+)?"
    r"(khó\s+hiểu|nhàm\s+chán|khô\s+khan|buồn\s+ngủ)\b",
    re.IGNORECASE,
)


def normalize_positive_negation_idioms(text: str) -> str:
    """Normalize Vietnamese idiomatic negation compliments into compound positive tokens.

    In linear bag-of-ngrams models (TF-IDF + LinearSVC / LogisticRegression / NaiveBayes),
    idiomatic compliments containing negation words (e.g., ``"thì không ai bằng thầy"``,
    ``"số hai thì không ai số một"``, ``"không chê vào đâu được"``) otherwise trigger
    high-weight negative unigrams/bigrams like ``"không"`` and ``"thì không"``.

    This deterministic transformation:
    1. Binds the idiomatic negation phrase with underscores so standalone ``"không"``
       or ``"thì không"`` tokens are neutralized.
    2. Injects positive semantic anchor terms already present in the UIT-VSFC training
       vocabulary so linear classifiers recognize the positive polarity.
    """
    result = _IDIOM_SECOND_TO_NONE_RE.sub("số_một rất tốt tuyệt vời", text)
    result = _IDIOM_NO_ONE_BETTER_RE.sub("không_ai_bằng rất tốt tuyệt vời", result)
    result = _IDIOM_NO_RIVAL_RE.sub("không_ai_bằng rất tốt tuyệt vời", result)
    result = _IDIOM_BEYOND_REPROACH_RE.sub("không_chê_được rất tốt tuyệt vời", result)

    def _replace_negated_trait(match: re.Match[str]) -> str:
        trait = _WHITESPACE_RE.sub("_", match.group(1).strip().lower())
        return f"không_{trait} dễ hiểu thú vị"

    result = _IDIOM_NEGATED_NEGATIVE_TRAIT_RE.sub(_replace_negated_trait, result)
    return _WHITESPACE_RE.sub(" ", result).strip()


def preprocess_text(
    text: str,
    unicode_form: str = "NFC",
    lowercase: bool = True,
    word_segmentation: bool = False,
    normalize_idioms: bool = True,
) -> str:
    """Normalize a single Vietnamese feedback string deterministically.

    Preserves Vietnamese diacritics, negation words, intensifiers, and
    emotional punctuation (e.g., ``!``, ``?``).

    Args:
        text: Input string to normalize.
        unicode_form: Unicode normalization form (default ``"NFC"``).
        lowercase: Whether to lowercase the text (default ``True``).
        word_segmentation: Optional non-neural word segmentation flag
            (default ``False``).
        normalize_idioms: Whether to normalize Vietnamese positive-negation
            idioms such as ``"không ai bằng"`` or ``"số hai thì không ai số một"``
            (default ``True``).

    Returns:
        Normalized string.

    Raises:
        ValueError: If ``text`` is not a ``str`` or ``unicode_form`` is invalid.
    """
    if not isinstance(text, str):
        raise ValueError("Input text must be a string")

    if unicode_form not in _VALID_UNICODE_FORMS:
        raise ValueError(
            f"Unsupported unicode_form '{unicode_form}'. "
            f"Expected one of {sorted(_VALID_UNICODE_FORMS)}."
        )

    normalized = unicodedata.normalize(unicode_form, text)
    normalized = _CONTROL_CHAR_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    if lowercase:
        normalized = normalized.lower()

    if normalize_idioms:
        normalized = normalize_positive_negation_idioms(normalized)

    if word_segmentation:
        logger.warning(
            "word_segmentation=True requested, but no verified non-neural "
            "Vietnamese word segmenter is enabled; falling back to whitespace "
            "normalization."
        )

    return normalized


def preprocess_from_config(
    text: str,
    preprocessing_config: dict | None = None,
) -> str:
    """Preprocess a single text using a configuration dictionary.

    Args:
        text: Input string to normalize.
        preprocessing_config: Optional mapping with keys ``unicode``,
            ``lowercase``, ``word_segmentation``, and ``normalize_idioms``.

    Returns:
        Normalized string.
    """
    cfg = preprocessing_config or {}
    unicode_form = cfg.get("unicode", "NFC")
    lowercase = cfg.get("lowercase", True)
    word_segmentation = cfg.get("word_segmentation", False)
    normalize_idioms = cfg.get("normalize_idioms", True)
    return preprocess_text(
        text,
        unicode_form=unicode_form,
        lowercase=lowercase,
        word_segmentation=word_segmentation,
        normalize_idioms=normalize_idioms,
    )


def preprocess_texts(
    texts: Iterable[str],
    preprocessing_config: dict | None = None,
) -> list[str]:
    """Preprocess an iterable or Series of strings using shared config.

    Args:
        texts: Iterable (e.g., list or pandas Series) of strings.
        preprocessing_config: Optional preprocessing configuration dict.

    Returns:
        List of normalized strings.

    Raises:
        ValueError: If ``texts`` is ``None``, a bare string/bytes object, or
            contains non-string items.
    """
    if texts is None or isinstance(texts, (str, bytes)):
        raise ValueError("texts must be an iterable of strings, not None or a single string")

    return [preprocess_from_config(item, preprocessing_config) for item in texts]
