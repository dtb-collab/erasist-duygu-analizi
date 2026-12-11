"""
ERAsist BERTurk Türkçe Duygu Sınıflandırma Modeli Eğitim Betiği

Temel model: dbmdz/bert-base-turkish-cased
Özellikler:
- CUDA GPU varsa fp16 karma duyarlıklı eğitim; GPU yoksa otomatik CPU modu
- GPU belleği (VRAM) yetersiz kalırsa batch_size düşürüp gradient accumulation ile yeniden deneme
- Sınıf dengesizliğine karşı yumuşatılmış sınıf ağırlıklı CrossEntropyLoss
- En iyi doğrulama Macro-F1 skoruna sahip modeli kaydetme
- Eğitim yarıda kesilirse models/checkpoints/ altındaki son kontrol noktasından devam etme
- Test verisini eğitim sırasında KESİNLİKLE kullanmaz
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
BEST_MODEL_DIR = MODELS_DIR / "erasist-emotion-berturk"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"

BASE_MODEL_NAME = "dbmdz/bert-base-turkish-cased"


class WeightedEmotionTrainer(Trainer):
    """Sınıf dengesizliğini gidermek için ağırlıklı çapraz entropi kaybı kullanan Trainer."""

    def __init__(self, class_weights: torch.Tensor, label_smoothing: float = 0.05, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device, dtype=logits.dtype)
        loss_fct = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
    }


def validate_label_alignment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_config: dict[str, Any],
) -> None:
    """Veri seti etiketlerinin label_config ile birebir uyumlu olduğunu doğrular."""
    labels = label_config["labels"]
    label2id = label_config["label2id"]
    for split_name, split_df in [("train", train_df), ("val", val_df)]:
        observed_pairs = set(zip(split_df["label"].tolist(), split_df["label_id"].tolist()))
        for lbl, lid in observed_pairs:
            if lbl not in label2id or label2id[lbl] != int(lid):
                raise ValueError(
                    f"{split_name} bölümünde etiket uyuşmazlığı: ({lbl}, {lid}) != {label2id}"
                )
        missing = set(range(len(labels))) - set(split_df["label_id"].unique().tolist())
        if missing:
            raise ValueError(f"{split_name} bölümünde eksik sınıf ID'leri: {missing}")


def build_tokenized_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "labels"}), preserve_index=False)

    def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    ds = ds.map(tokenize_fn, batched=True, batch_size=2000, remove_columns=["text"])
    return ds


def run_training(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    config_path = PROCESSED_DIR / "label_config.json"

    if not train_path.exists() or not val_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            "Ön işlenmiş veri dosyaları bulunamadı. Önce `python prepare_dataset.py` çalıştırın."
        )

    label_config = json.loads(config_path.read_text(encoding="utf-8"))
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    validate_label_alignment(train_df, val_df, label_config)

    labels: list[str] = label_config["labels"]
    label2id: dict[str, int] = {str(k): int(v) for k, v in label_config["label2id"].items()}
    id2label: dict[int, str] = {int(k): str(v) for k, v in label_config["id2label"].items()}
    class_weights = torch.tensor(label_config["class_weights_smoothed"], dtype=torch.float32)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Eğitim cihazı: {'CUDA (' + device_name + ')' if use_cuda else 'CPU'}")
    print(f"Temel model: {BASE_MODEL_NAME} | Sınıf sayısı: {len(labels)}")
    print(f"Eğitim örnekleri: {len(train_df):,} | Doğrulama örnekleri: {len(val_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_ds = build_tokenized_dataset(train_df, tokenizer, args.max_length)
    val_ds = build_tokenized_dataset(val_df, tokenizer, args.max_length)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    batch_size = args.batch_size if args.batch_size is not None else (32 if use_cuda else 16)
    grad_accum = args.grad_accum if args.grad_accum is not None else (1 if use_cuda else 2)
    eval_batch_size = max(16, batch_size * 2) if use_cuda else max(8, batch_size)

    resume_ckpt = None
    if not args.fresh and CHECKPOINT_DIR.exists():
        resume_ckpt = get_last_checkpoint(str(CHECKPOINT_DIR))
        if resume_ckpt:
            print(f"Önceki kontrol noktası bulundu, kaldığı yerden devam edilecek: {resume_ckpt}")

    while True:
        try:
            steps_per_epoch = max(1, math.ceil(len(train_ds) / (batch_size * grad_accum)))
            total_steps = steps_per_epoch * args.epochs
            warmup_steps = max(1, int(total_steps * 0.06))
            eval_save_steps = max(250, steps_per_epoch // 2)

            print(
                f"Eğitim hiperparametreleri -> epochs={args.epochs}, lr={args.lr}, "
                f"batch_size={batch_size}, grad_accum={grad_accum}, "
                f"fp16={use_cuda}, eval/save_steps={eval_save_steps}, max_len={args.max_length}"
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                BASE_MODEL_NAME,
                num_labels=len(labels),
                id2label=id2label,
                label2id=label2id,
            )

            training_args = TrainingArguments(
                output_dir=str(CHECKPOINT_DIR),
                num_train_epochs=args.epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=eval_batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=args.lr,
                weight_decay=0.01,
                warmup_steps=warmup_steps,
                fp16=use_cuda,
                eval_strategy="steps",
                eval_steps=eval_save_steps,
                save_strategy="steps",
                save_steps=eval_save_steps,
                save_total_limit=2,
                load_best_model_at_end=True,
                metric_for_best_model="macro_f1",
                greater_is_better=True,
                logging_strategy="steps",
                logging_steps=max(50, eval_save_steps // 4),
                dataloader_num_workers=0,
                report_to=[],
                seed=args.seed,
                use_cpu=not use_cuda,
            )

            trainer = WeightedEmotionTrainer(
                class_weights=class_weights,
                label_smoothing=0.05,
                model=model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                processing_class=tokenizer,
                data_collator=data_collator,
                compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            )

            train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
            break
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if batch_size <= 4:
                raise RuntimeError("GPU belleği minimum batch_size=4 ile dahi yetersiz kaldı.")
            batch_size = max(4, batch_size // 2)
            grad_accum *= 2
            eval_batch_size = max(8, batch_size)
            resume_ckpt = get_last_checkpoint(str(CHECKPOINT_DIR)) if CHECKPOINT_DIR.exists() else None
            print(
                f"[OOM Uyarısı] GPU belleği doldu. batch_size={batch_size}, "
                f"grad_accum={grad_accum} ile yeniden deneniyor..."
            )

    val_metrics = trainer.evaluate()
    print("\n=== EN İYİ MODEL DOĞRULAMA SONUÇLARI ===")
    for k, v in val_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    trainer.save_model(str(BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(BEST_MODEL_DIR))

    emotion_config = {
        "base_model": BASE_MODEL_NAME,
        "labels": labels,
        "id2label": {str(k): v for k, v in id2label.items()},
        "label2id": label2id,
        "max_length": args.max_length,
        "low_confidence_threshold": 0.55,
        "best_val_metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in val_metrics.items()},
    }
    (BEST_MODEL_DIR / "emotion_config.json").write_text(
        json.dumps(emotion_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    history = {
        "train_metrics": train_result.metrics,
        "val_metrics": val_metrics,
        "log_history": trainer.state.log_history,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric_macro_f1": trainer.state.best_metric,
        "hyperparameters": {
            "base_model": BASE_MODEL_NAME,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_length": args.max_length,
            "fp16": use_cuda,
            "device": device_name,
        },
    }
    (RESULTS_DIR / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nEn iyi model ve tokenizer kaydedildi -> {BEST_MODEL_DIR}")
    print(f"Eğitim geçmişi kaydedildi -> {RESULTS_DIR / 'training_history.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BERTurk Türkçe duygu sınıflandırma modelini eğit.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="GPU olsa bile CPU kullan.")
    parser.add_argument("--fresh", action="store_true", help="Önceki kontrol noktasından devam etme.")
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
