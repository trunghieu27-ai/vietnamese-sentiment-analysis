"""Fine-tune a two-head PhoBERT (sentiment + topic) on UIT-VSFC (experiments MT01 / MT02).

Design: docs/superpowers/specs/2026-12-08-multitask-aspects-design.md.
- loss = CE(sentiment) + CE(topic; MT02 uses balanced topic weights); early stopping on the mean of
  the two validation Macro-F1s.
- Gate (fixed before training): a config is eligible iff its mean sentiment val Macro-F1 over seeds
  is >= ``transformer.multitask.sentiment_gate``. Among eligible configs take the best mean topic
  val Macro-F1, then the seed with the best (sentiment + topic) / 2. Test is never used.
- Saves to ``transformer.multitask.output_dir``; ``--promote`` makes it ``models/phobert`` (after backing
  up the current model to ``models/phobert_v2``) only when eligible.

CLI:
    python -m src.dl.train_multitask --config configs/config.yaml [--seeds 42] [--max-epochs N] [--promote]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from src.data_loader import load_config, load_uit_vsfc
from src.dl import segmentation
from src.dl.augmentation import apply_train_augmentation, load_train_augmentation
from src.dl.multitask import RobertaForMultiTask
from src.dl.predictor import TransformerSentimentPipeline, encode, save_transformer_artifacts
from src.dl.topic_head import TOPIC_LABELS_VI, compute_topic_metrics
from src.dl.train_topic import _train_svm_baseline
from src.dl.train_transformer import compute_class_weights, fit_temperature, load_segmented_splits
from src.evaluate import compute_metrics
from src.preprocessing import (
    LABELS,
    PHOBERT_PREPROCESSING_CONFIG,
    PHOBERT_PREPROCESSING_VERSION,
    TOPIC_LABELS,
)
from src.train import _append_experiments_csv, _compute_config_hash, _get_git_commit, _get_package_versions

logger = logging.getLogger(__name__)

EXPERIMENTS: dict[str, str | None] = {"MT01": None, "MT02": "balanced"}
NUM_SENTIMENT = 3
NUM_TOPIC = 4


def _load_model(model_source: str | Path) -> RobertaForMultiTask:
    # Build the config first: a base checkpoint's config has no num_topic_labels, and transformers 5
    # forwards unknown from_pretrained kwargs to __init__ instead of the config.
    config = AutoConfig.from_pretrained(
        model_source,
        num_labels=NUM_SENTIMENT,
        id2label={i: LABELS[i] for i in range(NUM_SENTIMENT)},
        label2id={LABELS[i]: i for i in range(NUM_SENTIMENT)},
    )
    config.num_topic_labels = NUM_TOPIC
    return RobertaForMultiTask.from_pretrained(model_source, config=config)


def _batched_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device: str):
    model.eval()
    sent, topic = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = encode(tokenizer, texts[start : start + batch_size], max_length)
            out = model(**{k: v.to(device) for k, v in batch.items()})
            sent.append(out.logits.float().cpu().numpy())
            topic.append(out.topic_logits.float().cpu().numpy())
    return np.concatenate(sent), np.concatenate(topic)


def _val_metrics(y_sent, sent_logits, y_topic, topic_logits) -> dict[str, float]:
    s = compute_metrics(y_sent, sent_logits.argmax(1))
    t = compute_topic_metrics(y_topic, topic_logits.argmax(1))
    return {
        "val_macro_f1": s["macro_f1"],
        "val_neutral_f1": s["neutral_f1"],
        "val_accuracy": s["accuracy"],
        "val_topic_macro_f1": t["macro_f1"],
        "val_topic_accuracy": t["accuracy"],
        "val_topic_facility_f1": t["per_class_f1"]["2"],
        "val_mean_macro_f1": (s["macro_f1"] + t["macro_f1"]) / 2.0,
    }


def train_one_run(
    tcfg: dict,
    splits: dict[str, pd.DataFrame],
    seed: int,
    topic_class_weight: str | None,
    model_source: str | Path,
    device: str,
) -> dict[str, Any]:
    """Fine-tune once; keep the epoch with the best mean (sentiment, topic) val Macro-F1."""
    set_seed(seed)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = _load_model(model_source).to(device)

    max_length = int(tcfg["max_length"])
    train_bs, eval_bs = int(tcfg["train_batch_size"]), int(tcfg["eval_batch_size"])
    epochs, patience = int(tcfg["epochs"]), int(tcfg["early_stopping_patience"])
    use_amp = bool(tcfg.get("fp16", False)) and device.startswith("cuda")

    x_train = splits["train"]["sentence_seg"].tolist()
    ys_train = splits["train"]["sentiment"].astype(int).to_numpy()
    yt_train = splits["train"]["topic"].astype(int).to_numpy()
    x_val = splits["validation"]["sentence_seg"].tolist()
    ys_val = splits["validation"]["sentiment"].astype(int).to_numpy()
    yt_val = splits["validation"]["topic"].astype(int).to_numpy()

    sent_loss = nn.CrossEntropyLoss()
    topic_weight = None
    if topic_class_weight == "balanced":
        topic_weight = torch.tensor(compute_class_weights(yt_train, NUM_TOPIC), dtype=torch.float32, device=device)
    topic_loss = nn.CrossEntropyLoss(weight=topic_weight)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": float(tcfg["weight_decay"])},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=float(tcfg["learning_rate"]))
    total_steps = max(1, ((len(x_train) + train_bs - 1) // train_bs) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(float(tcfg["warmup_ratio"]) * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(seed)

    best: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).tolist()
        running = 0.0
        for start in range(0, len(order), train_bs):
            idx = order[start : start + train_bs]
            batch = encode(tokenizer, [x_train[i] for i in idx], max_length)
            batch = {k: v.to(device) for k, v in batch.items()}
            ys = torch.as_tensor(ys_train[idx], dtype=torch.long, device=device)
            yt = torch.as_tensor(yt_train[idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
            loss = sent_loss(out.logits.float(), ys) + topic_loss(out.topic_logits.float(), yt)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.item()) * len(idx)

        sent_logits, topic_logits = _batched_logits(model, tokenizer, x_val, max_length, eval_bs, device)
        m = _val_metrics(ys_val, sent_logits, yt_val, topic_logits)
        history.append({"epoch": epoch, "train_loss": running / len(x_train), **m})
        logger.info(
            "seed=%s topic_cw=%s epoch=%s sent=%.4f topic=%.4f", seed, topic_class_weight, epoch,
            m["val_macro_f1"], m["val_topic_macro_f1"],
        )
        if best is None or m["val_mean_macro_f1"] > best["val_metrics"]["val_mean_macro_f1"]:
            best = {
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "val_metrics": m,
                "val_logits": sent_logits,
                "val_topic_logits": topic_logits,
                "best_epoch": epoch,
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    vocab_size = len(tokenizer)
    del model, optimizer, scheduler
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    assert best is not None
    return {**best, "train_seconds": time.perf_counter() - started, "history": history, "vocab_size": vocab_size}


def select_config(summaries: dict[str, dict], gate: float) -> tuple[str, list[str]]:
    """Return (selected config, eligible configs). Eligible: mean sentiment val Macro-F1 >= gate.

    With eligible configs pick the best mean topic val Macro-F1; with none, fall back to the best
    mean sentiment val Macro-F1 (reported, never promoted).
    """
    eligible = [e for e, s in summaries.items() if s["val_macro_f1_mean"] >= gate]
    if eligible:
        return max(eligible, key=lambda e: summaries[e]["val_topic_macro_f1_mean"]), eligible
    return max(summaries, key=lambda e: summaries[e]["val_macro_f1_mean"]), []


def run_multitask_training(
    config_path: str | Path = "configs/config.yaml",
    *,
    segmenter=None,
    model_source: str | Path | None = None,
    seeds: list[int] | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    tcfg = dict(config["transformer"])
    mcfg = dict(tcfg.get("multitask") or {})
    if max_epochs is not None:
        tcfg["epochs"] = int(max_epochs)
    seeds = [int(s) for s in (seeds or tcfg["seeds"])]
    model_source = model_source or tcfg["base_model"]
    segmenter = segmenter or segmentation.get_segmenter(tcfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate = float(mcfg.get("sentiment_gate", 0.0))
    allowed = list(mcfg.get("topic_class_weight", [None, "balanced"]))
    experiments = {e: cw for e, cw in EXPERIMENTS.items() if cw in allowed}

    reports_dir = Path(config["output"].get("reports_dir", "reports"))
    models_dir = Path(config["output"].get("models_dir", "models"))
    run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}_mt"
    run_dir = reports_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    raw = load_uit_vsfc(config=config)
    augment_files = [str(f) for f in (tcfg.get("augment_train_files") or [])]
    augmentation = load_train_augmentation(augment_files, raw, tcfg.get("protected_eval_files") or [])
    augmented = apply_train_augmentation(raw, augmentation)
    splits = load_segmented_splits(config, segmenter, augmented)
    ys_val = splits["validation"]["sentiment"].astype(int).to_numpy()
    yt_val = splits["validation"]["topic"].astype(int).to_numpy()

    seed_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    best_runs: dict[str, dict] = {}
    for exp_id, cw in experiments.items():
        for seed in seeds:
            logger.info("Training %s (topic class_weight=%s) seed=%s on %s", exp_id, cw, seed, device)
            r = train_one_run(tcfg, splits, seed, cw, model_source, device)
            seed_rows.append({
                "experiment_id": exp_id, "seed": seed, **r["val_metrics"],
                "best_epoch": r["best_epoch"], "train_seconds": r["train_seconds"],
            })
            if exp_id not in best_runs or (
                r["val_metrics"]["val_mean_macro_f1"] > best_runs[exp_id]["val_metrics"]["val_mean_macro_f1"]
            ):
                best_runs[exp_id] = {**r, "seed": seed}
        rows = [x for x in seed_rows if x["experiment_id"] == exp_id]
        summaries[exp_id] = {"topic_class_weight": cw, "seeds": seeds,
                             "train_seconds": float(sum(x["train_seconds"] for x in rows))}
        for key in ("val_macro_f1", "val_neutral_f1", "val_topic_macro_f1", "val_topic_facility_f1"):
            arr = np.array([x[key] for x in rows])
            summaries[exp_id][f"{key}_mean"] = float(arr.mean())
            summaries[exp_id][f"{key}_std"] = float(arr.std(ddof=0))

    selected, eligible = select_config(summaries, gate)
    winner = best_runs[selected]
    temperature = fit_temperature(winner["val_logits"], ys_val)
    topic_temperature = fit_temperature(winner["val_topic_logits"], yt_val)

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
        "model_name": "PhoBERT-base-v2 (cảm xúc + chủ đề)",
        "model_key": "phobert",
        "model_type": "transformer",
        "architecture": "multitask",
        "experiment_id": selected,
        "run_id": run_id,
        "base_model": str(tcfg["base_model"]),
        "label_mapping": {str(k): v for k, v in LABELS.items()},
        "topic_label_mapping": {str(k): v for k, v in TOPIC_LABELS.items()},
        "topic_label_mapping_vi": {str(k): v for k, v in TOPIC_LABELS_VI.items()},
        "preprocessing_config": dict(PHOBERT_PREPROCESSING_CONFIG),
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "segmenter": {"backend": tcfg.get("segmenter", {}).get("backend"), "name": "vncorenlp-rdrsegmenter"},
        "max_length": int(tcfg["max_length"]),
        "temperature": temperature,
        "topic_temperature": topic_temperature,
        "seed": winner["seed"],
        "topic_class_weight": experiments[selected],
        "best_epoch": winner["best_epoch"],
        "train_params": train_params,
        "train_device": device,
        "validation_metrics": winner["val_metrics"],
        "seed_summary": summaries,
        "gate": {
            "sentiment_gate": gate,
            "rule": "mean sentiment val Macro-F1 over seeds >= gate",
            "eligible_configs": eligible,
            "promoted_eligible": bool(eligible),
        },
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
    output_dir = Path(mcfg.get("output_dir", "models/phobert_mt"))
    save_transformer_artifacts(pipeline, output_dir, metadata)

    svm, svm_info = _train_svm_baseline(config, augmented)
    (models_dir / "candidates").mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, models_dir / "candidates" / "svm_topic_baseline.joblib")

    pd.DataFrame(seed_rows).to_csv(run_dir / "mt_seeds.csv", index=False, encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({
        "run_id": run_id, "selected_experiment": selected, "selected_seed": winner["seed"],
        "temperature": temperature, "topic_temperature": topic_temperature, "gate": metadata["gate"],
        "experiments": summaries, "svm_topic_baseline": {"C": svm_info["C"], "val_macro_f1": svm_info["val_macro_f1"]},
        "history": {e: run["history"] for e, run in best_runs.items()},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_experiments_csv(reports_dir / "experiments.csv", [
        {
            "run_id": run_id, "experiment_id": e, "model": "PhoBERT multitask", "feature_type": "phobert_wseg",
            "best_params": json.dumps({"topic_class_weight": s["topic_class_weight"], **train_params}),
            "cv_macro_f1": None,
            "val_macro_f1": round(s["val_macro_f1_mean"], 6),
            "val_neutral_f1": round(s["val_neutral_f1_mean"], 6),
            "train_seconds": round(s["train_seconds"], 4),
            "vocab_size": best_runs[e]["vocab_size"],
            "status": "completed",
        }
        for e, s in summaries.items()
    ])
    return {"run_id": run_id, "selected_experiment": selected, "selected_seed": winner["seed"],
            "eligible": eligible, "output_dir": str(output_dir)}


def promote_multitask(config: dict) -> bool:
    """Copy the multitask artifact over ``transformer.output_dir`` if its gate passed.

    The current model is backed up once to ``<output_dir>_v2``. Returns whether it promoted.
    """
    tcfg = config["transformer"]
    src = Path((tcfg.get("multitask") or {}).get("output_dir", "models/phobert_mt"))
    dst = Path(tcfg.get("output_dir", "models/phobert"))
    meta_file = src / "metadata.json"
    if not meta_file.is_file():
        logger.warning("Không có mô hình đa tác vụ tại %s", src)
        return False
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if not meta.get("gate", {}).get("promoted_eligible"):
        logger.warning("Mô hình đa tác vụ không qua ngưỡng cảm xúc; giữ nguyên %s", dst)
        return False
    if not (src / "model.safetensors").is_file():
        logger.warning("Thiếu trọng số %s; giữ nguyên %s", src / "model.safetensors", dst)
        return False
    backup = dst.parent / f"{dst.name}_v2"
    staged = dst.parent / f"{dst.name}.new"
    old = dst.parent / f"{dst.name}.old"
    try:
        # A backup only counts if it holds weights; a partial one is rebuilt via a temp copy.
        if dst.exists() and not (backup / "model.safetensors").is_file():
            tmp_backup = dst.parent / f"{backup.name}.tmp"
            shutil.rmtree(tmp_backup, ignore_errors=True)
            shutil.copytree(dst, tmp_backup)
            shutil.rmtree(backup, ignore_errors=True)
            tmp_backup.rename(backup)
        shutil.rmtree(staged, ignore_errors=True)
        shutil.copytree(src, staged)
        if dst.exists():
            dst.rename(old)
        try:
            staged.rename(dst)
        except OSError:
            if old.exists() and not dst.exists():
                old.rename(dst)  # roll back
            raise
        shutil.rmtree(old, ignore_errors=True)
    except OSError as exc:
        shutil.rmtree(staged, ignore_errors=True)
        logger.error(
            "Không thay được %s (%s). Hãy tắt app Streamlit hoặc tiến trình đang mở mô hình rồi chạy lại.",
            dst, exc,
        )
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune two-head PhoBERT (sentiment + topic).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--promote", action="store_true", help="Chỉ thay models/phobert (không train).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.promote:
        print("Đã thay mô hình chính." if promote_multitask(load_config(args.config)) else "Không thay mô hình chính.")
        return
    result = run_multitask_training(args.config, seeds=args.seeds, max_epochs=args.max_epochs)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
