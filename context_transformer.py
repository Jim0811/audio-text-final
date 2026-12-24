import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel, set_seed
from transformers.modeling_outputs import SequenceClassifierOutput

from dialogue_context import (
    HISTORY_SECONDS, HISTORY_TURNS, RUNS, context_scores, encode_clips, load_transfer_model,
    prepare_dialogue, single_scores,
)
from iemocap_data import LABELS, SESSIONS, summarize
from whisper_transcripts import ASR_MODEL


class ContextConfig(PretrainedConfig):
    model_type = "iemocap_context_transformer"

    def __init__(self, feature_dim=1792, hidden_size=48, num_attention_heads=4, dropout=0.2, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.dropout = dropout


def pack_context(current, previous):
    """Position zero is the target. Positions 1..3 go from newest to oldest."""
    turns = [current, *reversed(previous[-HISTORY_TURNS:])]
    values = torch.stack([torch.cat(turn, dim=-1) for turn in turns], dim=-2)
    padded = F.pad(values, (0, 0, 0, HISTORY_TURNS + 1 - len(turns)))
    mask = torch.arange(padded.size(-2), device=padded.device) >= len(turns)
    return {"turns": padded, "padding_mask": mask.expand(padded.shape[:-1])}


class ContextTransformer(PreTrainedModel):
    config_class = ContextConfig
    main_input_name = "turns"

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.features = nn.Linear(config.feature_dim, width)
        self.scores = nn.Linear(2 * config.num_labels, width)
        self.position = nn.Embedding(HISTORY_TURNS + 1, width)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=config.num_attention_heads, dim_feedforward=2 * width,
            dropout=config.dropout, activation="gelu", batch_first=True,
        )
        self.importance = nn.Linear(width, 1, bias=False)
        self.correction = nn.Linear(width, config.num_labels)
        self.post_init()
        # Start at the existing dialogue baseline, then learn both mixing and class corrections.
        nn.init.zeros_(self.importance.weight)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, turns, padding_mask, labels=None):
        features, raw, text = turns.split(
            (self.config.feature_dim, self.config.num_labels, self.config.num_labels), dim=-1,
        )
        positions = torch.arange(turns.size(1), device=turns.device)
        tokens = self.features(features) + self.scores(torch.cat((raw - text, text), dim=-1))
        # Every valid token is either this utterance or a completed prior utterance.
        hidden = self.encoder(tokens + self.position(positions), src_key_padding_mask=padding_mask)
        past_count = (~padding_mask[:, 1:]).sum(dim=1, keepdim=True)
        # With zero learned scores the current turn and all prior turns split the mass equally.
        prior = (positions > 0) * past_count.clamp_min(1).float().log()
        attention = self.importance(hidden).squeeze(-1) - prior
        weights = attention.masked_fill(padding_mask, -torch.inf).softmax(dim=-1)
        pooled = (raw * weights.unsqueeze(-1)).sum(dim=1)
        single = single_scores(raw[:, 0], text[:, 0])
        logits = torch.where(past_count > 0, pooled, single) + self.correction(hidden[:, 0])
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


class ContextDataset(torch.utils.data.Dataset):
    def __init__(self, examples, history, turns, revision):
        self.examples = examples
        self.history = history
        self.turns = turns
        self.revision = revision

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        target = self.examples[index]
        past = [self.turns[key] for key in self.history[target.id]]
        return {**pack_context(self.turns[target.id], past), "labels": target.label}

    def fixed_logits(self):
        results = []
        for target in self.examples:
            current = self.turns[target.id]
            previous = [self.turns[key].logits for key in self.history[target.id]]
            single = single_scores(current.logits, current.text_logits)
            results.append(context_scores(current.logits, single, previous))
        return torch.stack(results)


def context_dataset(root, split, device, base, tokenizer, reuse, expected_revision=None):
    examples, history, ordered, records = prepare_dialogue(root, split, device, reuse)
    revision = next(iter(records.values()))["revision"]
    if expected_revision is not None and revision != expected_revision:
        raise ValueError(f"Whisper revision for {split} differs from the training transcripts")
    turns = encode_clips(base, tokenizer, ordered, records, device, batch_size=1 if split == "test" else 8)
    return ContextDataset(examples, history, turns, revision)


@torch.inference_mode()
def test_report(model, dataset, device):
    from emotion_model import evaluation_report, metric_scores

    model.eval()
    predictions = []
    for batch in torch.utils.data.DataLoader(dataset, batch_size=64):
        output = model(turns=batch["turns"].to(device), padding_mask=batch["padding_mask"].to(device))
        predictions.append(output.logits.cpu())
    logits = torch.cat(predictions)
    labels = torch.tensor([row.label for row in dataset.examples])
    report = evaluation_report(dataset.examples, logits.argmax(1).numpy(), ASR_MODEL, uses_audio=True)
    fixed = dataset.fixed_logits()
    report.update(
        recipe="context-transformer",
        test_loss=F.cross_entropy(logits, labels).item(),
        parent_checkpoint="runs/emotion-transfer/model",
        whisper_revision=dataset.revision,
        history_seconds=HISTORY_SECONDS,
        history_turns=HISTORY_TURNS,
        fixed_context={
            **metric_scores(labels.numpy(), fixed.argmax(1).numpy()),
            "loss": F.cross_entropy(fixed, labels).item(),
        },
    )
    report["accuracy_gain_pp"] = 100 * (report["accuracy"] - report["fixed_context"]["accuracy"])
    report["above_80pct"] = bool(report["accuracy"] > 0.8)
    return report


def write_context_report(path, report):
    from emotion_model import write_report

    write_report(path, report)
    print(
        f"Session 5 | Fixed context {report['fixed_context']['accuracy']:.2%} | "
        f"Context Transformer {report['accuracy']:.2%} ({report['accuracy_gain_pp']:+.2f} pp) | "
        f"Macro-F1 {report['macro_f1']:.2%} | Loss {report['test_loss']:.4f} | "
        f"Above 80%: {'yes' if report['above_80pct'] else 'no'}"
    )


def train_context(args, root, device):
    from emotion_model import create_trainer
    from training_plots import save_training_plots

    base, tokenizer = load_transfer_model(device)
    print("Preparing training turns from Sessions 1-3 and validation turns from Session 4.", flush=True)
    training = context_dataset(root, "train", device, base, tokenizer, args.whisper_transcripts)
    validation = context_dataset(
        root, "validation", device, base, tokenizer, args.whisper_transcripts, training.revision,
    )
    set_seed(42)
    config = ContextConfig(
        feature_dim=base.classifier.in_features,
        dropout=args.dropout,
        whisper_revision=training.revision,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
    )
    model = ContextTransformer(config)
    print(f"Training context transformer: {len(training)} train, {len(validation)} validation.", flush=True)
    trainer = create_trainer(args, device, model, training, validation)
    trainer.train()
    trainer.save_model(str(args.output_dir / "model"))

    history = [row for row in trainer.state.log_history if "eval_loss" in row]
    selected = next(row for row in history if row["step"] == trainer.state.best_global_step)
    print(f"Selected epoch {selected['epoch']} on Session 4. Evaluating Session 5.", flush=True)
    test = context_dataset(root, "test", device, base, tokenizer, args.whisper_transcripts, training.revision)
    report = test_report(model, test, device)
    report.update(
        selection_metric=trainer.args.metric_for_best_model,
        starting_validation_accuracy=history[0]["eval_accuracy"],
        starting_validation_loss=history[0]["eval_loss"],
        selected_epoch=selected["epoch"],
        selected_validation_accuracy=selected["eval_accuracy"],
        selected_validation_loss=selected["eval_loss"],
        selected_validation_macro_f1=selected["eval_macro_f1"],
        lowest_validation_loss=min(row["eval_loss"] for row in history),
        best_validation_macro_f1=max(row["eval_macro_f1"] for row in history),
        validation_epochs_at_or_above_80pct=[row["epoch"] for row in history if row["eval_accuracy"] >= 0.8],
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        splits={
            split: {"sessions": SESSIONS[split], **summarize(dataset.examples)}
            for split, dataset in (("train", training), ("validation", validation), ("test", test))
        },
    )
    write_context_report(args.output_dir / "metrics.json", report)
    save_training_plots(args.output_dir, trainer.state.log_history, report)


def evaluate_trained_context(root, checkpoint, device):
    model = ContextTransformer.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).to(device)
    base, tokenizer = load_transfer_model(device)
    test = context_dataset(
        root, "test", device, base, tokenizer, RUNS / "whisper_transcripts.jsonl", model.config.whisper_revision,
    )
    write_context_report(checkpoint.parent / "audio_metrics.json", test_report(model, test, device))
