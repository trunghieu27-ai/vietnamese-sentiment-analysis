"""Headless EDA and model-evaluation figure generation using Matplotlib & Seaborn."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import load_config, load_uit_vsfc
from src.feature_extraction import (
    build_tfidf_vectorizer,
    compute_truncated_svd_2d,
    get_top_tfidf_terms,
)
from src.preprocessing import LABELS, TOPIC_LABELS, preprocess_texts

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
SENTIMENT_ORDER = [0, 1, 2]
SENTIMENT_PALETTE = {
    "Negative": "#d62728",
    "Neutral": "#ff7f0e",
    "Positive": "#2ca02c",
}


def generate_eda_figures(
    splits: dict[str, pd.DataFrame],
    output_dir: str | Path = "reports/figures",
    tfidf_config: dict | None = None,
    preprocessing_config: dict | None = None,
) -> list[str]:
    """Generate and save the 5 EDA figures from train/validation/test splits."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    df_train = splits["train"].copy()
    df_train["sentiment_label"] = df_train["sentiment"].astype(int).map(LABELS)

    # 1. split_and_sentiment_distribution.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    split_names = [s for s in ("train", "validation", "test") if s in splits]
    split_counts = [len(splits[s]) for s in split_names]
    bars = axes[0].bar(split_names, split_counts, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    axes[0].set_title("Dataset Split Sample Counts")
    axes[0].set_xlabel("Split")
    axes[0].set_ylabel("Samples")
    for bar, count in zip(bars, split_counts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    label_counts = df_train["sentiment_label"].value_counts().reindex(
        [LABELS[i] for i in SENTIMENT_ORDER], fill_value=0
    )
    total_train = max(1, len(df_train))
    label_pct = (label_counts / total_train) * 100.0
    sent_bars = axes[1].bar(
        label_counts.index,
        label_pct.values,
        color=[SENTIMENT_PALETTE[lbl] for lbl in label_counts.index],
    )
    axes[1].set_title("Train Split Sentiment Distribution (%)")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Percentage (%)")
    for bar, cnt, pct in zip(sent_bars, label_counts.values, label_pct.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{pct:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    p1 = out_dir / "split_and_sentiment_distribution.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. sentence_length_distribution.png
    df_train["char_length"] = df_train["sentence"].astype(str).str.len()
    df_train["word_count"] = df_train["sentence"].astype(str).str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for lbl in [LABELS[i] for i in SENTIMENT_ORDER]:
        subset = df_train[df_train["sentiment_label"] == lbl]
        axes[0].hist(
            subset["word_count"],
            bins=30,
            alpha=0.5,
            label=lbl,
            color=SENTIMENT_PALETTE[lbl],
        )
        axes[1].hist(
            subset["char_length"],
            bins=30,
            alpha=0.5,
            label=lbl,
            color=SENTIMENT_PALETTE[lbl],
        )
    axes[0].set_title("Train Word Count Distribution by Sentiment")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[1].set_title("Train Character Length Distribution by Sentiment")
    axes[1].set_xlabel("Character Length")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    fig.tight_layout()
    p2 = out_dir / "sentence_length_distribution.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. topic_sentiment_heatmap.png
    if "topic" in df_train.columns:
        df_train["topic_label"] = (
            df_train["topic"].astype(int).map(lambda t: TOPIC_LABELS.get(t, str(t)))
        )
        ctab = pd.crosstab(df_train["topic_label"], df_train["sentiment_label"])
        col_order = [LABELS[i] for i in SENTIMENT_ORDER if LABELS[i] in ctab.columns]
        ctab = ctab[col_order]
    else:
        ctab = pd.DataFrame({"count": df_train["sentiment_label"].value_counts()})

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(ctab, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
    ax.set_title("Train Split Topic × Sentiment Heatmap")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Topic")
    fig.tight_layout()
    p3 = out_dir / "topic_sentiment_heatmap.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p3))

    # Preprocess train sentences for TF-IDF EDA plots
    cleaned_train = preprocess_texts(df_train["sentence"].tolist(), preprocessing_config)
    base_cfg = dict(tfidf_config) if tfidf_config is not None else {}

    # 4. top_tfidf_ngrams.png
    uni_cfg = dict(base_cfg)
    uni_cfg["analyzer"] = "word"
    uni_cfg["ngram_range"] = (1, 1)
    uni_vec = build_tfidf_vectorizer(uni_cfg)
    X_uni = uni_vec.fit_transform(cleaned_train)
    top_uni = get_top_tfidf_terms(uni_vec, X_uni, y=None, top_k=15)

    bi_cfg = dict(base_cfg)
    bi_cfg["analyzer"] = "word"
    bi_cfg["ngram_range"] = (2, 2)
    bi_vec = build_tfidf_vectorizer(bi_cfg)
    X_bi = bi_vec.fit_transform(cleaned_train)
    top_bi = get_top_tfidf_terms(bi_vec, X_bi, y=None, top_k=15)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    if not top_uni.empty:
        top_uni_plot = top_uni.iloc[::-1]
        axes[0].barh(top_uni_plot["term"], top_uni_plot["mean_tfidf"], color="#1f77b4")
    axes[0].set_title("Train Top 15 Unigrams (Mean TF-IDF)")
    axes[0].set_xlabel("Mean TF-IDF")

    if not top_bi.empty:
        top_bi_plot = top_bi.iloc[::-1]
        axes[1].barh(top_bi_plot["term"], top_bi_plot["mean_tfidf"], color="#ff7f0e")
    axes[1].set_title("Train Top 15 Bigrams (Mean TF-IDF)")
    axes[1].set_xlabel("Mean TF-IDF")

    fig.tight_layout()
    p4 = out_dir / "top_tfidf_ngrams.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. tfidf_svd_2d.png
    full_cfg = dict(base_cfg)
    full_cfg["ngram_range"] = tuple(full_cfg.get("ngram_range", (1, 2)))
    full_vec = build_tfidf_vectorizer(full_cfg)
    X_tfidf = full_vec.fit_transform(cleaned_train)
    coords_2d, explained_var = compute_truncated_svd_2d(X_tfidf, random_state=42)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    y_train_labels = df_train["sentiment_label"].to_numpy()
    for lbl in [LABELS[i] for i in SENTIMENT_ORDER]:
        mask = y_train_labels == lbl
        if np.any(mask):
            ax.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                label=lbl,
                color=SENTIMENT_PALETTE[lbl],
                alpha=0.45,
                s=14,
            )
    ax.set_title(
        f"Train TF-IDF TruncatedSVD 2D Projection (Visualization Only, "
        f"Explained Var: {explained_var:.2%})"
    )
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    ax.legend(title="Sentiment", markerscale=1.8)
    fig.tight_layout()
    p5 = out_dir / "tfidf_svd_2d.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p5))

    return saved_paths


def generate_evaluation_figures(
    metrics_df: pd.DataFrame,
    confusion_matrices: dict,
    output_dir: str | Path = "reports/figures",
) -> list[str]:
    """Generate and save model comparison and winner confusion matrix plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # 1. model_comparison.png
    metric_cols = [
        ("val_macro_f1", "Val Macro-F1"),
        ("test_accuracy", "Test Accuracy"),
        ("test_macro_f1", "Test Macro-F1"),
        ("test_neutral_f1", "Test Neutral F1"),
    ]
    available_metrics = [(col, label) for col, label in metric_cols if col in metrics_df.columns]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    if not metrics_df.empty and available_metrics:
        x = np.arange(len(metrics_df))
        width = 0.8 / len(available_metrics)
        colors = ["#4c72b0", "#55a868", "#c44e52", "#dd8452"]
        for idx, (col, label) in enumerate(available_metrics):
            offset = (idx - (len(available_metrics) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                metrics_df[col].astype(float),
                width=width,
                label=label,
                color=colors[idx % len(colors)],
            )
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.008,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_df["model_name"].tolist())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Locked Candidate Model Comparison (Validation & Test)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p1 = out_dir / "model_comparison.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. confusion_matrix_winner.png
    winner_cm = None
    winner_name = "Winning Model"
    if "raw" in confusion_matrices and "normalized" in confusion_matrices:
        winner_cm = confusion_matrices
        winner_name = str(confusion_matrices.get("model_name", winner_name))
    elif "winner" in confusion_matrices:
        winner_cm = confusion_matrices["winner"]
        winner_name = str(winner_cm.get("model_name", winner_name))
    else:
        if not metrics_df.empty and "is_winner" in metrics_df.columns:
            winners = metrics_df[metrics_df["is_winner"].astype(bool)]
            if not winners.empty:
                w_key = str(winners.iloc[0]["model_key"])
                winner_name = str(winners.iloc[0]["model_name"])
                winner_cm = confusion_matrices.get(w_key)
        if winner_cm is None:
            for entry in confusion_matrices.values():
                if isinstance(entry, dict) and entry.get("is_winner"):
                    winner_cm = entry
                    winner_name = str(entry.get("model_name", winner_name))
                    break
        if winner_cm is None and confusion_matrices:
            first_key = next(iter(confusion_matrices))
            winner_cm = confusion_matrices[first_key]
            if isinstance(winner_cm, dict):
                winner_name = str(winner_cm.get("model_name", first_key))

    if winner_cm is not None:
        raw_cm = np.asarray(winner_cm["raw"], dtype=int)
        norm_cm = np.asarray(winner_cm["normalized"], dtype=float)
        class_names = [LABELS[i] for i in SENTIMENT_ORDER]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.heatmap(
            raw_cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[0],
        )
        axes[0].set_title(f"{winner_name} — Test Confusion Matrix (Counts)")
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_ylabel("True Label")

        sns.heatmap(
            norm_cm,
            annot=True,
            fmt=".2%",
            cmap="Greens",
            vmin=0.0,
            vmax=1.0,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[1],
        )
        axes[1].set_title(f"{winner_name} — Test Confusion Matrix (Row-Normalized)")
        axes[1].set_xlabel("Predicted Label")
        axes[1].set_ylabel("True Label")

        fig.tight_layout()
        p2 = out_dir / "confusion_matrix_winner.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(p2))

    return saved_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate EDA and evaluation figures for Vietnamese Sentiment Analysis."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--stage",
        choices=["eda", "eval", "all"],
        default="eda",
        help="Which visualization stage to generate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    config = load_config(args.config)
    reports_dir = Path(config.get("output", {}).get("reports_dir", "reports"))
    figures_dir = reports_dir / "figures"

    generated: list[str] = []
    if args.stage in ("eda", "all"):
        splits = load_uit_vsfc(config_path=args.config, config=config)
        generated.extend(
            generate_eda_figures(
                splits=splits,
                output_dir=figures_dir,
                tfidf_config=config.get("tfidf"),
                preprocessing_config=config.get("preprocessing"),
            )
        )

    if args.stage in ("eval", "all"):
        metrics_path = reports_dir / "metrics.csv"
        eval_summary_path = reports_dir / "evaluation_summary.json"
        if not metrics_path.exists() or not eval_summary_path.exists():
            raise FileNotFoundError(
                f"Evaluation artifacts not found in {reports_dir}. Run `python -m src.evaluate` first."
            )
        metrics_df = pd.read_csv(metrics_path)
        with eval_summary_path.open("r", encoding="utf-8") as f:
            eval_summary = json.load(f)
        generated.extend(
            generate_evaluation_figures(
                metrics_df=metrics_df,
                confusion_matrices=eval_summary.get("confusion_matrices", {}),
                output_dir=figures_dir,
            )
        )

    print(f"Generated {len(generated)} figure(s):")
    for path in generated:
        print(f"  - {path}")
