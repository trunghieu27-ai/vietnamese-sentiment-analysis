"""Evaluate per-topic sentiment (clause splitting) on the hand-written multi-topic set.

The set (``data/augment/multi_topic_eval.csv``: sentence, aspects="topic:sentiment;...", note) is
evaluation-only. Compares ``src.aspects.analyze_aspects`` with the whole-sentence baseline
(one topic + one sentiment per comment).

CLI:
    python -m src.dl.aspect_eval --model models/phobert --out reports/aspect_eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.aspects import analyze_aspects
from src.preprocessing import preprocess_from_config

Pair = tuple[int, int]


def parse_aspects(value: str) -> list[Pair]:
    pairs: list[Pair] = []
    for item in str(value).split(";"):
        topic, _, sentiment = item.strip().partition(":")
        t, s = int(topic), int(sentiment)
        if t not in (0, 1, 2, 3) or s not in (0, 1, 2):
            raise ValueError(f"Cặp chủ đề:cảm xúc không hợp lệ: {item!r}")
        pairs.append((t, s))
    return pairs


def _prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_aspects(gold: list[list[Pair]], pred: list[list[Pair]]) -> dict[str, float]:
    """Micro P/R/F1 over topic sets and (topic, sentiment) pair sets, plus exact-match rate."""
    out: dict[str, float] = {"n": len(gold)}
    for name, key in (("topic", lambda pairs: {t for t, _ in pairs}), ("pair", lambda pairs: set(pairs))):
        tp = n_pred = n_gold = 0
        for g, p in zip(gold, pred):
            gs, ps = key(g), key(p)
            tp += len(gs & ps)
            n_pred += len(ps)
            n_gold += len(gs)
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = _prf(tp, n_pred, n_gold)
    out["exact_match"] = float(np.mean([set(g) == set(p) for g, p in zip(gold, pred)])) if gold else 0.0
    return out


def _fmt(pairs: list[Pair]) -> str:
    return ";".join(f"{t}:{s}" for t, s in pairs)


def run_aspect_eval(csv_path: str | Path, pipeline: Any, prep_config: dict | None) -> tuple[dict[str, Any], pd.DataFrame]:
    df = pd.read_csv(csv_path)
    gold = [parse_aspects(a) for a in df["aspects"]]
    pred_split: list[list[Pair]] = []
    pred_whole: list[list[Pair]] = []
    for sentence in df["sentence"]:
        aspects = analyze_aspects(sentence, pipeline, prep_config)
        pred_split.append([(a["topic_id"], a["sentiment_id"]) for a in aspects])
        cleaned = preprocess_from_config(sentence, prep_config)
        pred_whole.append([(
            int(np.argmax(pipeline.predict_topic_proba([cleaned])[0])),
            int(np.argmax(pipeline.predict_proba([cleaned])[0])),
        )])

    rows = pd.DataFrame({
        "sentence": df["sentence"],
        "gold": [_fmt(g) for g in gold],
        "pred_split": [_fmt(p) for p in pred_split],
        "pred_whole": [_fmt(p) for p in pred_whole],
        "exact_split": [set(g) == set(p) for g, p in zip(gold, pred_split)],
        "exact_whole": [set(g) == set(p) for g, p in zip(gold, pred_whole)],
        "note": df["note"] if "note" in df.columns else "",
    })
    result: dict[str, Any] = {
        "n": len(df),
        "split": score_aspects(gold, pred_split),
        "whole_sentence": score_aspects(gold, pred_whole),
        "by_note": {},
    }
    n_gold = [len(g) for g in gold]
    for label, mask in (("multi_topic", [k > 1 for k in n_gold]), ("single_topic_control", [k == 1 for k in n_gold])):
        idx = [i for i, m in enumerate(mask) if m]
        if idx:
            result["by_note"][label] = {
                "split": score_aspects([gold[i] for i in idx], [pred_split[i] for i in idx]),
                "whole_sentence": score_aspects([gold[i] for i in idx], [pred_whole[i] for i in idx]),
            }
    return result, rows


def main() -> None:
    from src.predict import load_model_artifacts

    parser = argparse.ArgumentParser(description="Evaluate per-topic sentiment on the multi-topic set.")
    parser.add_argument("--eval", default="data/augment/multi_topic_eval.csv")
    parser.add_argument("--model", default="models/phobert")
    parser.add_argument("--out", default="reports/aspect_eval")
    args = parser.parse_args()
    pipeline, metadata = load_model_artifacts(Path(args.model), Path(args.model) / "metadata.json")
    if not getattr(pipeline, "has_topic", False):
        raise SystemExit("Mô hình không có đầu phân loại chủ đề")
    result, rows = run_aspect_eval(args.eval, pipeline, metadata.get("preprocessing_config"))
    result["model"] = {"path": args.model, "run_id": metadata.get("run_id"), "model_name": metadata.get("model_name")}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("split", "whole_sentence"):
        s = result[name]
        print(f"{name:>15}: pair F1={s['pair_f1']:.3f} topic F1={s['topic_f1']:.3f} exact={s['exact_match']:.3f}")


if __name__ == "__main__":
    main()
