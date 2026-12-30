import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, recall_score,
)
from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

from iemocap_data import LABELS, SESSIONS


LABEL_IDS = list(range(len(LABELS)))
UNCLASSIFIED = -1
ACCURACY_TOLERANCE = 0.002  # 0.2 percentage points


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


def validation_candidates(log_history):
    """Keep the lowest loss at each eligible accuracy, ranked by loss, accuracy and age."""
    rows = [row for row in log_history if "eval_accuracy" in row]
    if not rows:
        return []
    minimum = max(row["eval_accuracy"] for row in rows) - ACCURACY_TOLERANCE
    by_accuracy = {}
    for row in rows:
        accuracy = row["eval_accuracy"]
        if accuracy + 1e-12 < minimum:
            continue
        if accuracy not in by_accuracy or row["eval_loss"] < by_accuracy[accuracy]["eval_loss"]:
            by_accuracy[accuracy] = row
    return sorted(by_accuracy.values(), key=lambda row: (row["eval_loss"], -row["eval_accuracy"], row["step"]))


class WeightEMA(TrainerCallback):
    """Average only the parameters optimized in this run, starting at the first update."""

    def __init__(self, decay):
        self.decay = decay
        self.averages = {}

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
        if getattr(optimizer, "step_was_skipped", False):
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.averages:
                self.averages[name] = param.detach().clone()
            else:
                self.averages[name].lerp_(param, 1.0 - self.decay)

    @contextmanager
    def applied(self, model):
        if not self.averages:
            raise ValueError("No optimizer updates available for EMA validation")
        originals = {}
        try:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        originals[param] = param.detach().clone()
                        param.copy_(self.averages[name])
            yield
        finally:
            with torch.no_grad():
                for param, value in originals.items():
                    param.copy_(value)


class EMATrainer(Trainer):
    """Validate and checkpoint the same EMA weights, then resume the live optimizer trajectory."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ema = WeightEMA(self.model.config.ema_decay)
        self.add_callback(self.ema)
        # Reuse cached turns, without the auxiliary examples or their human ratings.
        self.clean_training = [
            {k: v for k, v in row.items() if k not in {"aux_target", "aux_only"}}
            for row in self.train_dataset
        ]
        self.classification_totals = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,
        )
        if model.training:
            labels = inputs["labels"]
            logits = outputs.logits.detach().float()
            ce = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            if self.classification_totals is None:
                self.classification_totals = ce.new_zeros(3)
            self.classification_totals[0] += ce
            self.classification_totals[1] += labels.numel()
            self.classification_totals[2] += (logits.argmax(1) == labels).sum()
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs and self.classification_totals is not None:
            total, count, correct = self.accelerator.reduce(self.classification_totals, reduction="sum")
            logs["train_ce"] = (total / count).item()
            logs["train_accuracy"] = (correct / count).item()
            self.classification_totals = None
        super().log(logs, start_time)

    def _determine_best_metric(self, metrics, trial):
        improved = super()._determine_best_metric(metrics, trial)
        # Trainer has logged this epoch and uses best_global_step when saving and reloading.
        self.state.best_global_step = validation_candidates(self.state.log_history)[0]["step"]
        return improved

    def _sorted_checkpoints(self, *args, **kwargs):
        checkpoints = super()._sorted_checkpoints(*args, **kwargs)
        # A rising peak can disqualify today's winner. Protect each still-eligible
        # accuracy's lowest-loss checkpoint and the latest training state during rotation.
        protected = {f"checkpoint-{row['step']}" for row in validation_candidates(self.state.log_history)}
        protected.add(f"checkpoint-{self.state.global_step}")
        return sorted(checkpoints, key=lambda path: Path(path).name in protected)

    def _maybe_log_save_evaluate(self, *args, **kwargs):
        if self.control.should_evaluate or self.control.should_save:
            with self.ema.applied(self.model):
                return super()._maybe_log_save_evaluate(*args, **kwargs)
        return super()._maybe_log_save_evaluate(*args, **kwargs)

    @torch.no_grad()
    def evaluation_loop(self, *args, **kwargs):
        output = super().evaluation_loop(*args, **kwargs)
        # Measure the generalization gap on the same weights in eval mode. This
        # diagnostic pass must not trigger a second checkpoint or patience update.
        predictions, targets = [], []
        self.model.eval()
        for batch in self.get_eval_dataloader(self.clean_training):
            _, logits, labels = self.prediction_step(self.model, batch, prediction_loss_only=False)
            logits, labels = self.accelerator.gather_for_metrics((logits, labels))
            predictions.append(logits.float())
            targets.append(labels)
        logits, labels = torch.cat(predictions), torch.cat(targets)
        output.metrics.update(
            clean_train_ce=torch.nn.functional.cross_entropy(logits, labels).item(),
            clean_train_accuracy=(logits.argmax(1) == labels).float().mean().item(),
        )
        return output


def create_trainer(args, device, model, training, validation, *, tokenizer, collator, optimizer):
    # Retain every eligible correct count's best checkpoint and the latest epoch.
    save_limit = 2 + int(ACCURACY_TOLERANCE * len(validation))
    return EMATrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_ratio=0.05,
            weight_decay=optimizer.defaults["weight_decay"],
            optim="adamw_torch",
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            save_total_limit=save_limit,
            # EMA checkpoints are inference weights. The optimizer belongs to the live model.
            save_only_model=True,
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
    peak = max(history, key=lambda row: row["eval_accuracy"])
    if selected != validation_candidates(history)[0] or Path(checkpoint).name != f"checkpoint-{selected['step']}":
        raise ValueError("Restored checkpoint does not match the validation accuracy and loss selection.")
    trainer.save_model(str(output / "model"))
    print(
        f"Testing Session 5 with epoch {selected['epoch']:g} "
        f"(Session 4 accuracy {selected['eval_accuracy']:.2%}, {Path(checkpoint).name}).",
        flush=True,
    )
    report = {
        "selection_metric": "lowest_loss_near_peak_accuracy",
        "accuracy_tolerance": ACCURACY_TOLERANCE,
        "peak_validation_accuracy": peak["eval_accuracy"],
        "peak_validation_epoch": peak["epoch"],
        "selected_checkpoint": str(Path(checkpoint).resolve()),
        "selected_epoch": selected["epoch"],
        "selected_validation_accuracy": selected["eval_accuracy"],
        "selected_validation_loss": selected["eval_loss"],
        "selected_validation_macro_f1": selected["eval_macro_f1"],
        "best_validation_macro_f1": max(row["eval_macro_f1"] for row in history),
        "lowest_validation_loss": min(row["eval_loss"] for row in history),
        "validation_epochs_at_or_above_80pct": [row["epoch"] for row in history if row["eval_accuracy"] >= 0.8],
        "selected_clean_train_accuracy": selected["clean_train_accuracy"],
        "selected_clean_train_loss": selected["clean_train_ce"],
        "selected_accuracy_gap": selected["clean_train_accuracy"] - selected["eval_accuracy"],
        "selected_loss_gap": selected["eval_loss"] - selected["clean_train_ce"],
    }
    return report
