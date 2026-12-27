import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, recall_score,
)

from iemocap_data import LABELS, SESSIONS


LABEL_IDS = list(range(len(LABELS)))
UNCLASSIFIED = -1


def select_device(requested):
    cuda = torch.cuda.is_available()
    if requested == "cuda" and not cuda:
        raise ValueError("CUDA is unavailable. Check the PyTorch CUDA installation or use --device cpu.")
    if requested == "auto":
        return "cuda" if cuda else "cpu"
    return requested


def metric_scores(gold, predicted):
    return {
        "accuracy": accuracy_score(gold, predicted),
        "uar": recall_score(gold, predicted, labels=LABEL_IDS, average="macro", zero_division=0),
        "macro_f1": f1_score(gold, predicted, labels=LABEL_IDS, average="macro", zero_division=0),
    }


def evaluation_report(examples, predicted, text_source):
    gold = [item.label for item in examples]
    matrix = confusion_matrix(gold, predicted, labels=[*LABEL_IDS, UNCLASSIFIED])
    per_class = classification_report(
        gold, predicted, labels=LABEL_IDS, target_names=LABELS, output_dict=True, zero_division=0,
    )
    return {
        "test_sessions": SESSIONS["test"],
        "text_source": text_source,
        "input_modalities": ["audio", "text"],
        "utterances": len(examples),
        "unclassified": int(np.count_nonzero(np.asarray(predicted) == UNCLASSIFIED)),
        **metric_scores(gold, predicted),
        "per_emotion": {label: per_class[label] for label in LABELS},
        "confusion_matrix": {
            "actual_rows": LABELS,
            "predicted_columns": [*LABELS, "unclassified"],
            "counts": matrix[:len(LABELS)].tolist(),
        },
    }


def write_report(path, report):
    payload = json.dumps(report, indent=2)
    path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved report to {path}", file=sys.stderr)


def create_trainer(args, device, model, training, validation, *, tokenizer, collator, optimizer):
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    return Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=0.01,
            optim="adamw_torch",
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=2,
            use_cpu=device == "cpu",
            bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
            remove_unused_columns=False,
            report_to="none",
        ),
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=collator,
        optimizers=(optimizer, None),
        compute_metrics=lambda result: metric_scores(result.label_ids, result.predictions.argmax(axis=1)),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )


def train_and_save_best(trainer, output):
    trainer.train()  # load_best_model_at_end restores the selected weights before returning.
    checkpoint = trainer.state.best_model_checkpoint
    if checkpoint is None:
        raise ValueError("Training produced no best validation checkpoint for Session 5 testing.")

    history = [row for row in trainer.state.log_history if "eval_accuracy" in row]
    selected = next(row for row in history if row["step"] == trainer.state.best_global_step)
    trainer.save_model(str(output / "model"))
    print(
        f"Testing Session 5 with epoch {selected['epoch']:g} "
        f"(Session 4 accuracy {selected['eval_accuracy']:.2%}, {Path(checkpoint).name}).",
        flush=True,
    )
    report = {
        "selection_metric": trainer.args.metric_for_best_model,
        "selected_checkpoint": str(Path(checkpoint).resolve()),
        "selected_epoch": selected["epoch"],
        "selected_validation_accuracy": selected["eval_accuracy"],
        "selected_validation_loss": selected["eval_loss"],
        "selected_validation_macro_f1": selected["eval_macro_f1"],
        "best_validation_macro_f1": max(row["eval_macro_f1"] for row in history),
        "lowest_validation_loss": min(row["eval_loss"] for row in history),
        "validation_epochs_at_or_above_80pct": [row["epoch"] for row in history if row["eval_accuracy"] >= 0.8],
    }
    return report
