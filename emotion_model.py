import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DistilBertModel, TrainerCallback, Wav2Vec2Model

from audio_input import SAMPLE_RATE, load_waveform
from context_transformer import ContextConfig, ContextTransformer, pack_context
from cross_attention import AUDIO_MODEL, CrossAttentionClassifier, CrossAttentionConfig, SpeechTextCollator
from iemocap_data import LABELS, SESSIONS, clean_text, load_split, summarize
from whisper_transcripts import ASR_MODEL, CACHE_DIR, GENERATE_KWARGS, load_whisper, read_transcripts


TEXT_MODEL = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
LABEL_IDS = list(range(len(LABELS)))
UNCLASSIFIED = -1
EMOTION_ENCODER = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
EMOTION_REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
TRANSFER_CHECKPOINT = Path(__file__).resolve().parent / "runs/emotion-transfer/model"


class ValidationLossGuard(TrainerCallback):
    """Select higher validation accuracy subject to the parent model's validation loss."""

    def on_evaluate(self, args, state, control, metrics, model, **kwargs):
        if state.global_step == 0:
            self.start_loss = metrics["eval_loss"]
            self.start_accuracy = metrics["eval_accuracy"]
            self.start_weights = {
                name: param.detach().to("cpu", copy=True)
                for name, param in model.named_parameters() if param.requires_grad
            }
        metrics["eval_accuracy_under_loss_limit"] = (
            metrics["eval_accuracy"] if metrics["eval_loss"] <= self.start_loss else -1.0
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        if state.global_step == 0:
            state.best_metric = self.start_accuracy

    @torch.no_grad()
    def on_train_end(self, args, state, control, model, **kwargs):
        # Trainer restores a winning epoch. If none qualified, restore epoch zero.
        if state.best_model_checkpoint is None:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(self.start_weights[name])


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


def evaluation_report(examples, predicted, text_source, *, uses_audio, split="test"):
    gold = [item.label for item in examples]
    matrix = confusion_matrix(gold, predicted, labels=[*LABEL_IDS, UNCLASSIFIED])
    per_class = classification_report(
        gold, predicted, labels=LABEL_IDS, target_names=LABELS, output_dict=True, zero_division=0,
    )
    return {
        f"{split}_sessions": SESSIONS[split],
        "text_source": text_source,
        "input_modalities": ["audio", "text"] if uses_audio else ["text"],
        "utterances": len(examples),
        "unclassified": int(np.count_nonzero(np.asarray(predicted) == UNCLASSIFIED)),
        **metric_scores(gold, predicted),
        "per_emotion": {label: per_class[label] for label in LABELS},
        "confusion_matrix": {
            "actual_rows": LABELS,
            "predicted_columns": [*LABELS, "unclassified" if uses_audio else "no_transcript"],
            "counts": matrix[:len(LABELS)].tolist(),
        },
    }


def write_report(path, report):
    payload = json.dumps(report, indent=2)
    path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    print(f"Saved report to {path}", file=sys.stderr)


class SpeechTextDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, *, text_dropout=0.0, whisper_texts=None, whisper_probability=0.0):
        self.examples = examples
        primary_texts = [whisper_texts[item.id] if whisper_probability == 1 else item.text for item in examples]
        self.encoded = tokenizer(primary_texts, truncation=True)
        self.whisper_encoded = None
        if 0 < whisper_probability < 1:
            self.whisper_encoded = tokenizer([whisper_texts[item.id] for item in examples], truncation=True)
        self.whisper_probability = whisper_probability
        self.text_dropout = text_dropout
        self.empty_text = tokenizer("", truncation=True)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        if self.text_dropout and random.random() < self.text_dropout:
            row = self.empty_text
        else:
            encoded = self.encoded
            if self.whisper_encoded is not None and random.random() < self.whisper_probability:
                encoded = self.whisper_encoded
            row = {key: values[index] for key, values in encoded.items()}
        example = self.examples[index]
        return {**row, "audio": example.audio, "labels": example.label}


def build_training_model(args):
    if args.recipe == "emotion-lora":
        tokenizer = AutoTokenizer.from_pretrained(TRANSFER_CHECKPOINT, local_files_only=True, model_max_length=MAX_LENGTH)
        model = CrossAttentionClassifier.from_pretrained(TRANSFER_CHECKPOINT, local_files_only=True, use_safetensors=True)
        if (not model.config.emotion_transfer or model.config.fusion != "concat" or model.config.audio_lora_rank
                or model.config.id2label != dict(enumerate(LABELS))):
            raise ValueError(f"Expected the four-class emotion-transfer concat model at {TRANSFER_CHECKPOINT}")
        model.enable_audio_lora(rank=8)
        model.dropout.p = model.config.dropout = args.dropout
        return tokenizer, model

    transfer = args.recipe == "emotion-transfer"
    text_source = Path(__file__).resolve().parent / "runs/distilbert/model" if transfer else TEXT_MODEL
    tokenizer = AutoTokenizer.from_pretrained(text_source, model_max_length=MAX_LENGTH)
    text_encoder = DistilBertModel.from_pretrained(text_source, use_safetensors=True)
    if transfer:
        audio_encoder = Wav2Vec2Model.from_pretrained(
            EMOTION_ENCODER, revision=EMOTION_REVISION, cache_dir=CACHE_DIR, use_safetensors=True,
        )
    else:
        audio_encoder = Wav2Vec2Model.from_pretrained(AUDIO_MODEL, use_safetensors=True)
    config = CrossAttentionConfig(
        text_encoder_config=text_encoder.config.to_dict(),
        audio_encoder_config=audio_encoder.config.to_dict(),
        dropout=args.dropout,
        fusion=args.fusion,
        emotion_transfer=transfer,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
    )
    return tokenizer, CrossAttentionClassifier(config, text_encoder=text_encoder, audio_encoder=audio_encoder)


def create_trainer(args, device, model, training, validation, *, tokenizer=None, collator=None):
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    lora = args.recipe == "emotion-lora"
    context = args.recipe == "context-transformer"
    selection_metric = {
        "emotion-transfer": "loss",
        "emotion-lora": "accuracy_under_loss_limit",
        "context-transformer": "accuracy",
    }.get(args.recipe, "macro_f1")
    callbacks = [ValidationLossGuard()] if lora else []
    if args.early_stopping_patience is not None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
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
            eval_on_start=lora or context,
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model=selection_metric,
            greater_is_better=selection_metric != "loss",
            save_total_limit=2,
            use_cpu=device == "cpu",
            bf16=not context and device == "cuda" and torch.cuda.is_bf16_supported(),
            remove_unused_columns=False,
            report_to="none",
        ),
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=lambda result: metric_scores(result.label_ids, result.predictions.argmax(axis=1)),
        callbacks=callbacks,
    )


def train(args, root):
    from transformers import set_seed

    from training_plots import save_training_plots

    device = select_device(args.device)
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Training output already exists. Choose a new --output-dir: {output}")

    if args.recipe == "context-transformer":
        from context_transformer import train_context

        return train_context(args, root, device)

    examples = {split: load_split(root, split) for split in SESSIONS}
    for split, rows in examples.items():
        if {row.label for row in rows} != set(LABEL_IDS):
            raise ValueError(f"The {split} split needs utterances for all four emotions")

    whisper_texts = None
    revision = None
    if args.whisper_transcripts is not None:
        records = read_transcripts(args.whisper_transcripts)
        required = {row.id for rows in examples.values() for row in rows}
        missing = required - records.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} Whisper transcripts; run prepare-whisper to finish the cache")
        revisions = {records[key]["revision"] for key in required}
        if len(revisions) != 1:
            raise ValueError("Whisper train, validation and test transcripts must use the same model revision")
        revision = revisions.pop()
        whisper_texts = {key: records[key]["text"] for key in required}

    train_whisper_probability = 0.5 if whisper_texts is not None else 0.0
    eval_whisper_probability = 1.0 if whisper_texts is not None else 0.0
    test_text_source = ASR_MODEL if whisper_texts is not None else "official_transcript"
    print(f"Training audio and text with {args.fusion} on {device}: {len(examples['train'])} train, "
          f"{len(examples['validation'])} validation utterances", flush=True)
    if whisper_texts is not None:
        print("Training text: 50% official / 50% Whisper; validation and test text: Whisper", flush=True)
    set_seed(42)
    tokenizer, model = build_training_model(args)
    lora = args.recipe == "emotion-lora"
    trainer = create_trainer(
        args, device, model,
        training=SpeechTextDataset(
            examples["train"], tokenizer, text_dropout=args.text_dropout,
            whisper_texts=whisper_texts, whisper_probability=train_whisper_probability,
        ),
        validation=SpeechTextDataset(
            examples["validation"], tokenizer, whisper_texts=whisper_texts,
            whisper_probability=eval_whisper_probability,
        ),
        tokenizer=tokenizer,
        collator=SpeechTextCollator(tokenizer, model.config.max_audio_samples),
    )
    trainer.train()
    trainer.save_model(str(output / "model"))

    if whisper_texts is not None:
        # Match the individual waveforms used in the end-to-end Session 5 comparison.
        trainer.args.per_device_eval_batch_size = 1
    result = trainer.predict(SpeechTextDataset(
        examples["test"], tokenizer, whisper_texts=whisper_texts, whisper_probability=eval_whisper_probability,
    ))
    report = evaluation_report(
        examples["test"], result.predictions.argmax(axis=1), test_text_source, uses_audio=True,
    )
    report["splits"] = {
        split: {"sessions": SESSIONS[split], **summarize(rows)} for split, rows in examples.items()
    }
    history = [row for row in trainer.state.log_history if "eval_loss" in row]
    report["recipe"] = args.recipe
    report["selection_metric"] = trainer.args.metric_for_best_model
    report["best_validation_macro_f1"] = max(row["eval_macro_f1"] for row in history)
    report["lowest_validation_loss"] = min(row["eval_loss"] for row in history)
    report["validation_epochs_at_or_above_80pct"] = [row["epoch"] for row in history if row["eval_accuracy"] >= 0.8]
    report["test_loss"] = result.metrics["test_loss"]
    if model.config.emotion_transfer:
        report["audio_encoder"] = EMOTION_ENCODER
        report["audio_encoder_revision"] = EMOTION_REVISION
        report["text_encoder_checkpoint"] = "runs/distilbert/model"
    if lora:
        selected_step = trainer.state.best_global_step or 0
        selected = next(row for row in history if row["step"] == selected_step)
        report["parent_checkpoint"] = str(TRANSFER_CHECKPOINT)
        report["starting_validation_accuracy"] = history[0]["eval_accuracy"]
        report["starting_validation_loss"] = history[0]["eval_loss"]
        report["selected_epoch"] = selected["epoch"]
        report["selected_validation_accuracy"] = selected["eval_accuracy"]
        report["selected_validation_loss"] = selected["eval_loss"]
    report["text_dropout"] = args.text_dropout
    report["learning_rate"] = args.learning_rate
    report["fusion"] = args.fusion
    if revision is not None:
        report["whisper_revision"] = revision
        report["train_whisper_probability"] = train_whisper_probability
        report["validation_text_source"] = ASR_MODEL
    write_report(output / "metrics.json", report)
    save_training_plots(output, trainer.state.log_history, report)


def checkpoint_type(checkpoint):
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Trained classifier missing at {checkpoint}. Run train first.")
    return json.loads(config_path.read_text(encoding="utf-8"))["model_type"]


class SpeechEmotionRecognizer:
    def __init__(self, checkpoint, device):
        self.device = select_device(device)
        model_type = checkpoint_type(checkpoint)
        self.context_model = None
        revision = None
        if model_type == ContextConfig.model_type:
            self.context_model = ContextTransformer.from_pretrained(
                checkpoint, local_files_only=True, use_safetensors=True,
            ).to(self.device).eval()
            revision = self.context_model.config.whisper_revision
            checkpoint = TRANSFER_CHECKPOINT
            model_type = checkpoint_type(checkpoint)
        self.uses_audio = model_type == CrossAttentionConfig.model_type
        model_class = CrossAttentionClassifier if self.uses_audio else AutoModelForSequenceClassification
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.classifier = model_class.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True,
        ).to(self.device).eval()
        if self.classifier.config.id2label != dict(enumerate(LABELS)):
            raise ValueError(f"Unexpected emotion labels in {checkpoint}")
        if self.uses_audio:
            self.collator = SpeechTextCollator(self.tokenizer, self.classifier.config.max_audio_samples)
        self.asr, _ = load_whisper(self.device, revision)

    def _inputs(self, audio):
        waveform = load_waveform(audio)
        if not waveform.any():
            return "", None
        if self.uses_audio:
            waveform = waveform[:self.classifier.config.max_audio_samples]
        result = self.asr(
            {"array": waveform, "sampling_rate": SAMPLE_RATE},
            generate_kwargs=GENERATE_KWARGS,
        )
        transcript = clean_text(result["text"])
        if not transcript and not self.uses_audio:
            return "", None
        inputs = self.tokenizer(transcript, truncation=True, return_tensors="pt")
        if self.uses_audio:
            inputs.update(self.collator.audio_inputs([waveform]))
        return transcript, inputs.to(self.device)

    @torch.inference_mode()
    def recognize(self, audio, *, context=False, previous=()):
        transcript, inputs = self._inputs(audio)
        if inputs is None:
            return transcript, None
        if self.context_model is not None or context:
            from dialogue_context import HISTORY_TURNS, context_scores, encode_turns, single_scores

            current = encode_turns(self.classifier, inputs)
            past = []
            for path in previous[-HISTORY_TURNS:]:
                _, past_inputs = self._inputs(path)
                if past_inputs is not None:
                    past.append(encode_turns(self.classifier, past_inputs))
            if self.context_model is not None:
                logits = self.context_model(**pack_context(current, past)).logits[0]
            else:
                single = single_scores(current.logits, current.text_logits)
                logits = context_scores(current.logits, single, [turn.logits for turn in past])[0]
        else:
            logits = self.classifier(**inputs).logits[0]
        return transcript, logits.softmax(dim=-1).tolist()


def predict(args):
    if not args.audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")
    recognizer = SpeechEmotionRecognizer(args.checkpoint, args.device)
    transcript, probabilities = recognizer.recognize(args.audio, context=args.context, previous=args.previous or ())
    result = {"transcript": transcript, "emotion": None, "scores": {}}
    if probabilities is not None:
        best = int(np.argmax(probabilities))
        result.update(emotion=LABELS[best], scores=dict(zip(LABELS, probabilities, strict=True)))
    print(json.dumps(result, ensure_ascii=False, indent=2))


def evaluate_audio(args, root):
    from tqdm import tqdm

    if checkpoint_type(args.checkpoint) == ContextConfig.model_type:
        from context_transformer import evaluate_trained_context

        return evaluate_trained_context(root, args.checkpoint, select_device(args.device))

    examples = load_split(root, "test")
    recognizer = SpeechEmotionRecognizer(args.checkpoint, args.device)
    predictions = []
    for example in tqdm(examples, desc="Session5 audio"):
        _, probabilities = recognizer.recognize(example.audio)
        predictions.append(UNCLASSIFIED if probabilities is None else int(np.argmax(probabilities)))
    output = args.checkpoint.parent / "audio_metrics.json"
    write_report(output, evaluation_report(examples, predictions, ASR_MODEL, uses_audio=recognizer.uses_audio))
