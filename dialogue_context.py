from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from audio_input import load_waveform
from cross_attention import CrossAttentionClassifier, SpeechTextCollator
from iemocap_data import LABELS, dialogue_clips, load_split
from whisper_transcripts import ASR_MODEL, cache_transcripts, read_transcripts


HISTORY_SECONDS = 25
HISTORY_TURNS = 3
SINGLE_TEXT_WEIGHT = 0.75
HISTORY_WEIGHT = 0.5
RUNS = Path(__file__).resolve().parent / "runs"


class TurnFeatures(NamedTuple):
    embedding: torch.Tensor
    logits: torch.Tensor
    text_logits: torch.Tensor


def previous_turns(clips):
    """Index completed same-speaker turns without using any emotion labels."""
    groups = defaultdict(list)
    for clip in clips:
        groups[clip.audio.parent, clip.speaker].append(clip)

    history = {}
    for group in groups.values():
        group.sort(key=lambda clip: clip.end)
        for current in group:
            past = [
                clip.id for clip in group
                if current.start - HISTORY_SECONDS < clip.end <= current.start
            ]
            history[current.id] = past[-HISTORY_TURNS:]
    return history


def encode_turns(model, inputs):
    """Decompose the linear concat head, keeping its bias in the original score."""
    if not getattr(model.config, "emotion_transfer", False) or model.config.fusion != "concat":
        raise ValueError("Context inference requires an emotion-transfer concat checkpoint")
    features = model.fused_features(**inputs)
    width = model.text_encoder.config.dim
    logits = model.classifier(features).float()
    text = F.linear(features[:, :width], model.classifier.weight[:, :width]).float()
    return TurnFeatures(features.float(), logits, text)


def score_components(model, inputs):
    turn = encode_turns(model, inputs)
    return turn.logits, turn.text_logits


def single_scores(logits, text):
    return logits + (SINGLE_TEXT_WEIGHT - 1) * text


def context_scores(current, single, previous):
    if not previous:
        return single
    return torch.lerp(current, torch.stack(previous).mean(0), HISTORY_WEIGHT)


def load_transfer_model(device):
    from emotion_model import MAX_LENGTH, TRANSFER_CHECKPOINT

    model = CrossAttentionClassifier.from_pretrained(
        TRANSFER_CHECKPOINT, local_files_only=True, use_safetensors=True,
    ).to(device).requires_grad_(False).eval()
    if model.config.id2label != dict(enumerate(LABELS)):
        raise ValueError(f"Unexpected emotion labels in {TRANSFER_CHECKPOINT}")
    tokenizer = AutoTokenizer.from_pretrained(TRANSFER_CHECKPOINT, local_files_only=True, model_max_length=MAX_LENGTH)
    return model, tokenizer


@torch.no_grad()
def encode_clips(model, tokenizer, clips, records, device, batch_size):
    collator = SpeechTextCollator(tokenizer, model.config.max_audio_samples)
    mixed_precision = device == "cuda" and torch.cuda.is_bf16_supported()
    turns = {}
    for start in range(0, len(clips), batch_size):
        batch = clips[start:start + batch_size]
        texts = [records[clip.id]["text"] for clip in batch]
        inputs = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")
        inputs.update(collator.audio_inputs([load_waveform(clip.audio) for clip in batch]))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed_precision):
            encoded = encode_turns(model, inputs.to(device))
        features, logits, text = (tensor.cpu() for tensor in encoded)
        for clip, vector, raw, words in zip(batch, features, logits, text, strict=True):
            turns[clip.id] = TurnFeatures(vector, raw, words)
        if start % 400 == 0:
            print(f"Classified {start + len(batch)}/{len(clips)} clips", flush=True)
    return turns


def prepare_dialogue(root, split, device, reuse):
    output = RUNS / "emotion-context"
    clips = dialogue_clips(root, split)
    history = previous_turns(clips)
    targets = load_split(root, split)
    if any(row.id not in history for row in targets):
        raise ValueError("Missing dialogue timestamps for a scored utterance")
    cache = output / f"{split}_whisper.jsonl"
    cache_transcripts(clips, cache, reuse, device, 32)
    records = read_transcripts(cache)

    # Reproduce the original batch order for the scored clips, then score the remaining turns.
    by_id = {clip.id: clip for clip in clips}
    ordered = [by_id.pop(row.id) for row in targets] + list(by_id.values())
    return targets, history, ordered, records


def evaluate_context(root, split, device):
    from emotion_model import evaluation_report, write_report
    from training_plots import save_context_comparison

    output = RUNS / "emotion-context"
    targets, history, ordered, records = prepare_dialogue(root, split, device, RUNS / "whisper_transcripts.jsonl")
    model, tokenizer = load_transfer_model(device)
    turns = encode_clips(model, tokenizer, ordered, records, device, batch_size=1 if split == "test" else 8)
    base = {key: turn.logits for key, turn in turns.items()}
    single = {key: single_scores(turn.logits, turn.text_logits) for key, turn in turns.items()}
    contextual = {
        row.id: context_scores(base[row.id], single[row.id], [base[key] for key in history[row.id]])
        for row in targets
    }

    report = {
        "checkpoint": "runs/emotion-transfer/model",
        "whisper_revision": next(iter(records.values()))["revision"],
        "history_seconds": HISTORY_SECONDS,
        "history_turns": HISTORY_TURNS,
        "history_weight": HISTORY_WEIGHT,
        "single_text_weight": SINGLE_TEXT_WEIGHT,
        "targets_with_history": sum(bool(history[row.id]) for row in targets),
    }
    labels = torch.tensor([row.label for row in targets])
    for name, scores in (("baseline", base), ("single", single), ("context", contextual)):
        logits = torch.stack([scores[row.id] for row in targets])
        metrics = evaluation_report(targets, logits.argmax(-1).numpy(), ASR_MODEL, uses_audio=True, split=split)
        metrics["loss"] = F.cross_entropy(logits, labels).item()
        report[name] = metrics
    write_report(output / f"{split}_metrics.json", report)
    save_context_comparison(output / f"{split}_confusion_matrix.png", report, split)
