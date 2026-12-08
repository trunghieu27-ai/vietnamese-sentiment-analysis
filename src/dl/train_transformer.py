"""Fine-tune PhoBERT for 3-class sentiment on UIT-VSFC (experiments DL01 / DL02).

Protocol (docs/04-deep-learning-phobert.md §4): train on train only, choose the
configuration by mean validation Macro-F1 over seeds, lock the best seed of that
configuration, fit temperature scaling on its validation logits. Test is never used.

CLI:
    python -m src.dl.train_transformer --config configs/config.yaml [--seeds 42 43] [--max-epochs N]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.data_loader import load_config, load_uit_vsfc
from src.dl import segmentation
from src.dl.augmentation import apply_train_augmentation, load_train_augmentation
from src.dl.predictor import TransformerSentimentPipeline, encode, save_transformer_artifacts
from src.evaluate import compute_metrics
from src.preprocessing import (
    LABELS,
    PHOBERT_PREPROCESSING_CONFIG,
    PHOBERT_PREPROCESSING_VERSION,
    preprocess_texts,
)
from src.train import (
    _append_experiments_csv,
    _compute_config_hash,
    _get_git_commit,
    _get_package_versions,
)

logger = logging.getLogger(__name__)

EXPERIMENTS: dict[str, str | None] = {"DL01": None, "DL02": "balanced"}
NUM_LABELS = 3
SPLITS = ("train", "validation", "test")


def compute_class_weights(y: np.ndarray, num_classes: int = NUM_LABELS) -> np.ndarray:
    """Balanced class weights ``w_c = N / (K * n_c)`` (classes absent from ``y`` get count 1)."""
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(float)
    return len(y) / (num_classes * np.maximum(counts, 1.0))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Find T > 0 minimising the NLL of ``softmax(logits / T)`` (optimised in log-space with LBFGS)."""
    z = torch.tensor(np.array(logits, dtype=np.float64))
    target = torch.tensor(np.array(y, dtype=np.int64))
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(z / log_t.exp(), target)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def load_segmented_splits(
    config: dict,
    segmenter,
    splits: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Normalize (PhoBERT config) + word-segment every split, cached as ``phobert_seg_<split>.csv``."""
    if splits is None:
        splits = load_uit_vsfc(config=config)
    processed_dir = Path(config["dataset"].get("processed_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)

    out: dict[str, pd.DataFrame] = {}
    for name in SPLITS:
        df = splits[name]
        cache = processed_dir / f"phobert_seg_{name}.csv"
        if cache.is_file():
            cached = pd.read_csv(cache, keep_default_na=False)
            if (
                len(cached) == len(df)
                and "topic" in cached.columns
                and (cached["prep_version"] == PHOBERT_PREPROCESSING_VERSION).all()
                and cached["sentence"].tolist() == df["sentence"].tolist()
            ):
                out[name] = cached
                continue
        cleaned = preprocess_texts(df["sentence"].tolist(), PHOBERT_PREPROCESSING_CONFIG)
        segmented = segmenter.segment(cleaned)
        frame = pd.DataFrame(
            {
                "sentence": df["sentence"].tolist(),
                "sentence_seg": segmented,
                "sentiment": df["sentiment"].astype(int).tolist(),
                "topic": df["topic"].astype(int).tolist() if "topic" in df.columns else -1,
                "prep_version": PHOBERT_PREPROCESSING_VERSION,
            }
        )
        frame.to_csv(cache, index=False, encoding="utf-8")
        out[name] = frame
    return out


def _batched_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device: str) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = encode(tokenizer, texts[start : start + batch_size], max_length)
            batch = {k: v.to(device) for k, v in batch.items()}
            chunks.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _val_metric_dict(metrics: dict) -> dict[str, float]:
    return {
        "val_macro_f1": metrics["macro_f1"],
        "val_neutral_f1": metrics["neutral_f1"],
        "val_negative_f1": metrics["negative_f1"],
        "val_positive_f1": metrics["positive_f1"],
        "val_accuracy": metrics["accuracy"],
    }


def _load_model(model_source: str | Path):
    return AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=NUM_LABELS,
        id2label={i: LABELS[i] for i in range(NUM_LABELS)},
        label2id={LABELS[i]: i for i in range(NUM_LABELS)},
    )


def train_one_run(
    transformer_cfg: dict,
    splits: dict[str, pd.DataFrame],
    seed: int,
    class_weight: str | None,
    model_source: str | Path,
    device: str,
) -> dict[str, Any]:
    """Fine-tune once; keep the epoch with best (val Macro-F1, val Neutral F1)."""
    set_seed(seed)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = _load_model(model_source).to(device)

    max_length = int(transformer_cfg["max_length"])
    train_bs = int(transformer_cfg["train_batch_size"])
    eval_bs = int(transformer_cfg["eval_batch_size"])
    epochs = int(transformer_cfg["epochs"])
    patience = int(transformer_cfg["early_stopping_patience"])
    use_amp = bool(transformer_cfg.get("fp16", False)) and device.startswith("cuda")

    x_train = splits["train"]["sentence_seg"].tolist()
    y_train = splits["train"]["sentiment"].astype(int).to_numpy()
    x_val = splits["validation"]["sentence_seg"].tolist()
    y_val = splits["validation"]["sentiment"].astype(int).to_numpy()

    weight = None
    if class_weight == "balanced":
        weight = torch.tensor(compute_class_weights(y_train), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": float(transformer_cfg["weight_decay"])},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=float(transformer_cfg["learning_rate"]))
    steps_per_epoch = (len(x_train) + train_bs - 1) // train_bs
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(float(transformer_cfg["warmup_ratio"]) * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(seed)

    best: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).tolist()
        running = 0.0
        for start in range(0, len(order), train_bs):
            idx = order[start : start + train_bs]
            batch = encode(tokenizer, [x_train[i] for i in idx], max_length)
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = torch.as_tensor(y_train[idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(transformer_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.item()) * len(idx)

        val_logits = _batched_logits(model, tokenizer, x_val, max_length, eval_bs, device)
        metrics = compute_metrics(y_val, val_logits.argmax(axis=1))
        history.append({"epoch": epoch, "train_loss": running / len(x_train),
                        "val_macro_f1": metrics["macro_f1"], "val_neutral_f1": metrics["neutral_f1"]})
        logger.info("seed=%s cw=%s epoch=%s val_macro_f1=%.4f val_neutral_f1=%.4f",
                    seed, class_weight, epoch, metrics["macro_f1"], metrics["neutral_f1"])

        key = (metrics["macro_f1"], metrics["neutral_f1"])
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "val_metrics": _val_metric_dict(metrics),
                "val_logits": val_logits,
                "best_epoch": epoch,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    vocab_size = len(tokenizer)
    del model, optimizer, scheduler
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    assert best is not None
    return {
        "state_dict": best["state_dict"],
        "val_metrics": best["val_metrics"],
        "val_logits": best["val_logits"],
        "best_epoch": best["best_epoch"],
        "train_seconds": time.perf_counter() - started,
        "history": history,
        "vocab_size": vocab_size,
    }


def _rank_key(metrics: dict[str, float]) -> tuple[float, float]:
    return (metrics["val_macro_f1"], metrics["val_neutral_f1"])


def run_transformer_training(
    config_path: str | Path = "configs/config.yaml",
    *,
    segmenter=None,
    model_source: str | Path | None = None,
    seeds: list[int] | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    """Run DL01/DL02 over seeds, select by mean val Macro-F1, calibrate, save ``models/phobert``."""
    config = load_config(config_path)
    tcfg = dict(config["transformer"])
    if max_epochs is not None:
        tcfg["epochs"] = int(max_epochs)
    seeds = [int(s) for s in (seeds or tcfg["seeds"])]
    model_source = model_source or tcfg["base_model"]
    segmenter = segmenter or segmentation.get_segmenter(tcfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    reports_dir = Path(config["output"].get("reports_dir", "reports"))
    run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}_dl"
    run_dir = reports_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_splits = load_uit_vsfc(config=config)
    augment_files = [str(f) for f in (tcfg.get("augment_train_files") or [])]
    augmentation = load_train_augmentation(augment_files, raw_splits, tcfg.get("protected_eval_files") or [])
    if len(augmentation):
        logger.info("Appending %d augmentation rows to train from %s", len(augmentation), augment_files)
    splits = load_segmented_splits(config, segmenter, apply_train_augmentation(raw_splits, augmentation))
    y_val = splits["validation"]["sentiment"].astype(int).to_numpy()

    allowed = [cw for cw in tcfg.get("class_weight", [None, "balanced"])]
    experiments = {exp: cw for exp, cw in EXPERIMENTS.items() if cw in allowed}

    seed_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    best_runs: dict[str, dict] = {}
    for exp_id, cw in experiments.items():
        for seed in seeds:
            logger.info("Training %s (class_weight=%s) seed=%s on %s", exp_id, cw, seed, device)
            result = train_one_run(tcfg, splits, seed, cw, model_source, device)
            seed_rows.append({
                "experiment_id": exp_id, "seed": seed,
                "val_macro_f1": result["val_metrics"]["val_macro_f1"],
                "val_neutral_f1": result["val_metrics"]["val_neutral_f1"],
                "best_epoch": result["best_epoch"], "train_seconds": result["train_seconds"],
            })
            if exp_id not in best_runs or _rank_key(result["val_metrics"]) > _rank_key(best_runs[exp_id]["val_metrics"]):
                best_runs[exp_id] = {**result, "seed": seed}
            else:
                del result
        rows = [r for r in seed_rows if r["experiment_id"] == exp_id]
        macro = np.array([r["val_macro_f1"] for r in rows])
        neutral = np.array([r["val_neutral_f1"] for r in rows])
        summaries[exp_id] = {
            "class_weight": cw,
            "val_macro_f1_mean": float(macro.mean()), "val_macro_f1_std": float(macro.std(ddof=0)),
            "val_neutral_f1_mean": float(neutral.mean()), "val_neutral_f1_std": float(neutral.std(ddof=0)),
            "train_seconds": float(sum(r["train_seconds"] for r in rows)),
            "seeds": seeds,
        }

    selected = max(summaries, key=lambda e: (summaries[e]["val_macro_f1_mean"], summaries[e]["val_neutral_f1_mean"]))
    winner = best_runs[selected]
    temperature = fit_temperature(winner["val_logits"], y_val)

    model = _load_model(model_source)
    model.load_state_dict(winner["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    pipeline = TransformerSentimentPipeline(
        model, tokenizer, segmenter, max_length=int(tcfg["max_length"]), temperature=temperature, device="cpu"
    )

    package_versions = _get_package_versions()
    for pkg in ("torch", "transformers"):
        package_versions[pkg] = __import__(pkg).__version__
    train_params = {k: tcfg[k] for k in (
        "learning_rate", "train_batch_size", "eval_batch_size", "epochs", "warmup_ratio",
        "weight_decay", "grad_clip", "early_stopping_patience", "fp16")}
    metadata = {
        "model_name": "PhoBERT-base-v2",
        "model_key": "phobert",
        "model_type": "transformer",
        "experiment_id": selected,
        "run_id": run_id,
        "base_model": str(tcfg["base_model"]),
        "label_mapping": {str(k): v for k, v in LABELS.items()},
        "preprocessing_config": dict(PHOBERT_PREPROCESSING_CONFIG),
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "segmenter": {"backend": tcfg.get("segmenter", {}).get("backend"), "name": "vncorenlp-rdrsegmenter"},
        "max_length": int(tcfg["max_length"]),
        "temperature": temperature,
        "seed": winner["seed"],
        "class_weight": experiments[selected],
        "best_epoch": winner["best_epoch"],
        "train_params": train_params,
        "train_device": device,
        "validation_metrics": winner["val_metrics"],
        "seed_summary": summaries,
        "dataset_id": config["dataset"].get("id"),
        "dataset_revision": config["dataset"].get("revision"),
        "config_hash": _compute_config_hash(config),
        "git_commit": _get_git_commit(),
        "train_augmentation": {
            "files": augment_files,
            "rows": int(len(augmentation)),
            "sha256": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in augment_files},
        },
        "python_version": platform.python_version(),
        "package_versions": package_versions,
    }
    output_dir = Path(tcfg["output_dir"])
    save_transformer_artifacts(pipeline, output_dir, metadata)

    pd.DataFrame(seed_rows).to_csv(run_dir / "dl_seeds.csv", index=False, encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({
        "run_id": run_id, "selected_experiment": selected, "selected_seed": winner["seed"],
        "temperature": temperature, "experiments": summaries,
        "history": {exp: run["history"] for exp, run in best_runs.items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    _append_experiments_csv(reports_dir / "experiments.csv", [
        {
            "run_id": run_id, "experiment_id": exp_id, "model": "PhoBERT", "feature_type": "phobert_wseg",
            "best_params": json.dumps({"class_weight": s["class_weight"], **train_params}),
            "cv_macro_f1": None,
            "val_macro_f1": round(s["val_macro_f1_mean"], 6),
            "val_neutral_f1": round(s["val_neutral_f1_mean"], 6),
            "train_seconds": round(s["train_seconds"], 4),
            "vocab_size": best_runs[exp_id]["vocab_size"],
            "status": "completed",
        }
        for exp_id, s in summaries.items()
    ])

    return {"run_id": run_id, "selected_experiment": selected, "selected_seed": winner["seed"],
            "output_dir": str(output_dir)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT on UIT-VSFC (DL01/DL02).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    result = run_transformer_training(args.config, seeds=args.seeds, max_epochs=args.max_epochs)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
