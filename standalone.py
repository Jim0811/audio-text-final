"""Standalone EMA speech emotion recognition with temporal and dialogue attention."""

import shutil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoTokenizer, DistilBertConfig, DistilBertModel, PretrainedConfig, PreTrainedModel,
    Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model, set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from audio_input import SAMPLE_RATE, acoustic_measurements, load_waveform
from dialogue_context import (
    HISTORY_TURNS, LONG_HISTORY_SECONDS, LONG_HISTORY_TURNS, PARTNER_POSITION,
    dialogue_positions, dialogue_prosody, prepare_dialogue, previous_turns, prosody_features,
)
from iemocap_data import LABELS, SESSIONS, VOTE_CATEGORIES, clean_text, load_training_targets, summarize
from whisper_transcripts import ASR_FILES, ASR_MODEL, CACHE_DIR, GENERATE_KWARGS, load_whisper, whisper_snapshot


TEXT_MODEL = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
EMOTION_ENCODER = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
EMOTION_REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
TEXT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
WHISPER_REVISION = "e37978b90ca9030d5170a5c07aadb050351a65bb"
VAD_WEIGHT = 0.3
VAD_TEXT_LAYERS = 2
TEMPORAL_SEGMENTS = 6
PARTNER_TURNS = 3
CONTEXT_DROPOUT = 0.15
VOTE_WEIGHT = 0.2
SEED = 42


# The convolution stack needs at least 400 samples to produce one frame.
MIN_AUDIO_SAMPLES = 400


def speech_frames(encoder, input_values, audio_attention_mask):
    frames = encoder(input_values=input_values, attention_mask=audio_attention_mask).last_hidden_state
    lengths = audio_attention_mask.sum(dim=1)
    for kernel, stride in zip(encoder.config.conv_kernel, encoder.config.conv_stride, strict=True):
        lengths = (lengths - kernel) // stride + 1
    padding = torch.arange(frames.size(1), device=frames.device) >= lengths[:, None]
    return frames, padding


def temporal_audio_features(frames, padding, segments):
    """Pack whole-utterance statistics and ordered segment means from valid frames."""
    valid = frames.float().masked_fill(padding.unsqueeze(-1), 0)
    lengths = (~padding).sum(1, keepdim=True).clamp_min(1)
    mean = valid.sum(1) / lengths
    variance = valid.square().sum(1) / lengths - mean.square()
    deviation = variance.clamp_min(0).sqrt()

    # Use adaptive average pooling boundaries. Short clips may reuse a frame in multiple bins.
    bins = torch.arange(segments, device=frames.device)
    starts = (lengths * bins) // segments
    ends = (lengths * (bins + 1) + segments - 1) // segments
    prefix = F.pad(valid.cumsum(dim=1), (0, 0, 1, 0))
    start_values = prefix.gather(1, starts.unsqueeze(-1).expand(-1, -1, valid.size(-1)))
    end_values = prefix.gather(1, ends.unsqueeze(-1).expand(-1, -1, valid.size(-1)))
    local_means = (end_values - start_values) / (ends - starts).unsqueeze(-1)
    return torch.cat((mean.unsqueeze(1), deviation.unsqueeze(1), local_means), dim=1)


class TemporalAudioAttention(nn.Module):
    """Use the whole utterance to attend to how its acoustic features change over time."""

    def __init__(self, audio_width, width, segments, dropout):
        super().__init__()
        self.audio_norm = nn.LayerNorm(audio_width)
        self.projection = nn.Linear(audio_width, width)
        self.position = nn.Embedding(segments, width)
        self.attention = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.deviation = nn.Linear(audio_width, width)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, audio):
        query = self.projection(self.audio_norm(audio[:, :1]))
        segments = self.projection(self.audio_norm(audio[:, 2:])) + self.position.weight
        summary, _ = self.attention(query, segments, segments, need_weights=False)
        variation = self.deviation(audio[:, 1].log1p())
        return self.output_norm(summary[:, 0] + variation)


class StandaloneConfig(PretrainedConfig):
    model_type = "iemocap_standalone"

    def __init__(self, text_encoder_config=None, audio_encoder_config=None, hidden_size=128,
                 dropout=0.2, max_audio_samples=35 * SAMPLE_RATE, whisper_revision=WHISPER_REVISION,
                 vad_weight=VAD_WEIGHT, audio_segments=TEMPORAL_SEGMENTS, partner_turns=PARTNER_TURNS,
                 context_dropout=CONTEXT_DROPOUT, vote_weight=VOTE_WEIGHT, trainable_text_layers=VAD_TEXT_LAYERS,
                 label_smoothing=0.04, ema_decay=0.99, recipe="standalone-ema", **kwargs):
        super().__init__(**kwargs)
        self.text_encoder_config = text_encoder_config
        self.audio_encoder_config = audio_encoder_config
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.max_audio_samples = max_audio_samples
        self.whisper_revision = whisper_revision
        self.vad_weight = vad_weight
        self.audio_segments = audio_segments
        self.partner_turns = partner_turns
        self.context_dropout = context_dropout
        self.vote_weight = vote_weight
        self.trainable_text_layers = trainable_text_layers
        self.label_smoothing = label_smoothing
        self.ema_decay = ema_decay
        self.recipe = recipe


class StandaloneClassifier(PreTrainedModel):
    config_class = StandaloneConfig
    main_input_name = "turn_index"

    def __init__(self, config, text_encoder=None, audio_encoder=None):
        super().__init__(config)
        if text_encoder is None:
            text_encoder = DistilBertModel(DistilBertConfig.from_dict(config.text_encoder_config))
        if audio_encoder is None:
            audio_encoder = Wav2Vec2Model(Wav2Vec2Config.from_dict(config.audio_encoder_config))
        self.text_encoder = text_encoder
        self.audio_encoder = audio_encoder.requires_grad_(False).eval()
        width = config.hidden_size
        self.text_norm = nn.LayerNorm(text_encoder.config.dim)
        self.audio_norm = nn.LayerNorm(audio_encoder.config.hidden_size)
        self.fusion = nn.Linear(text_encoder.config.dim + audio_encoder.config.hidden_size, width)
        self.temporal_audio = TemporalAudioAttention(
            audio_encoder.config.hidden_size, width, config.audio_segments, config.dropout,
        )
        self.position = nn.Embedding(PARTNER_POSITION + config.partner_turns, width)
        self.dialogue = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=2 * width, dropout=config.dropout, activation="gelu", batch_first=True,
        )
        self.prosody = nn.Linear(3, width, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(width, config.num_labels)
        self.vad_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.text_encoder.embeddings.requires_grad_(False).eval()
        for layer in self.text_encoder.transformer.layer[:-config.trainable_text_layers]:
            layer.requires_grad_(False).eval()
        self.vote_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(VOTE_CATEGORIES)))
        self.post_init()

    def train(self, mode=True):
        super().train(mode)
        self.audio_encoder.eval()
        self.text_encoder.embeddings.eval()
        for layer in self.text_encoder.transformer.layer[:-self.config.trainable_text_layers]:
            layer.eval()
        return self

    @torch.no_grad()
    def encode_audio(self, waveforms, collator):
        # The fixed encoder runs once per clip, even when a turn is reused as history.
        inputs = collator.audio_inputs(waveforms)
        frames, padding = speech_frames(self.audio_encoder, **{k: v.to(self.device) for k, v in inputs.items()})
        return temporal_audio_features(frames, padding, self.config.audio_segments).cpu()

    def forward(self, turn_index, positions, input_ids, attention_mask, audio, prosody, labels=None,
                aux_index=None, vad_targets=None, vote_targets=None):
        words = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        features = torch.cat((self.text_norm(words[:, 0]), self.audio_norm(audio[:, 0])), dim=-1)
        turns = self.fusion(self.dropout(features)) + 0.25 * self.dropout(self.temporal_audio(audio))
        tokens = turns[turn_index.clamp_min(0)] + self.position(positions)
        padding = turn_index < 0
        if self.training and self.config.context_dropout:
            # Never mask the target. Learn to handle incomplete dialogue histories.
            history = padding[:, 1:]
            history |= torch.rand(history.shape, device=history.device) < self.config.context_dropout
        hidden = self.dialogue(tokens, src_key_padding_mask=padding)
        logits = self.classifier(self.dropout(hidden[:, 0] + self.prosody(prosody)))
        loss = None
        if labels is not None:
            smoothing = self.config.label_smoothing if self.training else 0.0
            loss = F.cross_entropy(logits.float(), labels, label_smoothing=smoothing)
        if self.training and labels is not None:
            if aux_index is None or vad_targets is None or vote_targets is None:
                raise ValueError("Missing training-set VAD ratings or categorical votes")
            # Auxiliary annotations enter the loss only, never the classifier inputs.
            auxiliary = turns[aux_index]
            vad_loss = F.smooth_l1_loss(self.vad_head(auxiliary).float(), vad_targets - 3.0)
            vote_loss = F.cross_entropy(self.vote_head(auxiliary).float(), vote_targets)
            loss = loss + self.config.vad_weight * vad_loss + self.config.vote_weight * vote_loss
        return SequenceClassifierOutput(loss=loss, logits=logits)


class DialogueCollator:
    def __init__(self, tokenizer, max_audio_samples):
        self.tokenizer = tokenizer
        self.max_audio_samples = max_audio_samples
        self.feature_extractor = Wav2Vec2FeatureExtractor(sampling_rate=SAMPLE_RATE, do_normalize=True)

    def audio_inputs(self, waveforms):
        clips = []
        for waveform in waveforms:
            clip = waveform[:self.max_audio_samples]
            if not clip.size:
                raise ValueError("An audio clip has no samples")
            if clip.size < MIN_AUDIO_SAMPLES:
                clip = np.pad(clip, (0, MIN_AUDIO_SAMPLES - clip.size))
            clips.append(clip)
        batch = self.feature_extractor(
            clips, sampling_rate=SAMPLE_RATE, padding=True, return_attention_mask=True, return_tensors="pt",
        )
        return {"input_values": batch.input_values, "audio_attention_mask": batch.attention_mask}

    def __call__(self, rows):
        # Encode only the real turns. Map them back to padded dialogue sequences for attention.
        length = max(len(row["turns"]) + len(row["partners"]) for row in rows)
        indices = torch.full((len(rows), length), -1, dtype=torch.long)
        positions = torch.zeros_like(indices)
        texts, audio = [], []
        for i, row in enumerate(rows):
            sequence = row["turns"] + row["partners"]
            roles = dialogue_positions(len(row["turns"]) - 1, row["recent"], len(row["partners"]))
            positions[i, :len(sequence)] = torch.tensor(roles)
            indices[i, :len(sequence)] = torch.arange(len(texts), len(texts) + len(sequence))
            for text, vector in sequence:
                texts.append(text)
                audio.append(vector)
        batch = {
            "turn_index": indices,
            "positions": positions,
            "prosody": torch.stack([row["prosody"] for row in rows]),
        }
        if "aux_target" in rows[0]:
            # Extra recordings have no dialogue position and only supervise the auxiliary heads.
            aux_index = indices[:, 0].tolist()
            targets = [row["aux_target"] for row in rows]
            for row in rows:
                for (text, vector), target in row["aux_only"]:
                    aux_index.append(len(texts))
                    texts.append(text)
                    audio.append(vector)
                    targets.append(target)
            batch["aux_index"] = torch.tensor(aux_index)
            batch["vad_targets"] = torch.tensor([target.vad for target in targets], dtype=torch.float32)
            batch["vote_targets"] = torch.tensor([target.votes for target in targets], dtype=torch.float32)
        batch["audio"] = torch.stack(audio)
        batch.update(self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt"))
        if "labels" in rows[0]:
            batch["labels"] = torch.tensor([row["labels"] for row in rows])
        return batch


def attach_training_targets(root, rows, examples, turns):
    targets = load_training_targets(root)
    missing = turns.keys() - targets.keys()
    if missing:
        raise ValueError(f"Missing training targets for {len(missing)} clips, including {min(missing)}")
    for row, example in zip(rows, examples, strict=True):
        row["aux_target"] = targets[example.id]
        row["aux_only"] = []
    # Keep one classification target per row and visit every remaining recording once per epoch.
    labeled = {example.id for example in examples}
    extra = (key for key in turns if key not in labeled)
    for i, key in enumerate(extra):
        rows[i % len(rows)]["aux_only"].append((turns[key], targets[key]))


def prepare_split(root, split, model, collator, cache, snapshot, reuse=None):
    examples, short, clips, records = prepare_dialogue(
        root, split, model.device.type, reuse, output=cache, snapshot=snapshot, revision=model.config.whisper_revision,
    )
    history = previous_turns(clips, seconds=LONG_HISTORY_SECONDS, limit=LONG_HISTORY_TURNS)
    partners = previous_turns(clips, seconds=LONG_HISTORY_SECONDS, limit=LONG_HISTORY_TURNS, partner=True)
    turns, measurements = {}, {}
    batch_size = 8
    for start in range(0, len(clips), batch_size):
        batch = clips[start:start + batch_size]
        waveforms = [load_waveform(clip.audio) for clip in batch]
        vectors = model.encode_audio(waveforms, collator)
        for clip, waveform, vector in zip(batch, waveforms, vectors, strict=True):
            measurements[clip.id] = acoustic_measurements(waveform)
            turns[clip.id] = (records[clip.id]["text"], vector)
        if start % 400 == 0:
            print(f"{split} audio: {start + len(batch)}/{len(clips)}", flush=True)
    acoustic = dialogue_prosody(partners, measurements)
    rows = [
        {
            "turns": [turns[row.id], *(turns[key] for key in reversed(history[row.id]))],
            "partners": [turns[key] for key in partners[row.id][::-1][:model.config.partner_turns]],
            "recent": len(short[row.id]),
            "prosody": acoustic[row.id],
            "labels": row.label,
        }
        for row in examples
    ]
    if split == "train":
        attach_training_targets(root, rows, examples, turns)
    return examples, rows


def build_model(dropout):
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, model_max_length=MAX_LENGTH)
    text = DistilBertModel.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, use_safetensors=True)
    audio = Wav2Vec2Model.from_pretrained(
        EMOTION_ENCODER, revision=EMOTION_REVISION, cache_dir=CACHE_DIR, use_safetensors=True,
    )
    config = StandaloneConfig(
        text_encoder_config=text.config.to_dict(), audio_encoder_config=audio.config.to_dict(),
        dropout=dropout,
        num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
    )
    return StandaloneClassifier(config, text_encoder=text, audio_encoder=audio), tokenizer


def load_bundle(checkpoint, device):
    model = StandaloneClassifier.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True)
    if model.config.id2label != dict(enumerate(LABELS)):
        raise ValueError(f"Unexpected emotion labels in {checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    return model.to(device).eval(), DialogueCollator(tokenizer, model.config.max_audio_samples)


def bundle_whisper(snapshot, checkpoint):
    destination = checkpoint / "whisper"
    destination.mkdir(exist_ok=True)
    for name in ASR_FILES:
        shutil.copyfile(snapshot / name, destination / name)


def evaluate_standalone(root, checkpoint, device, reuse=None):
    from emotion_model import evaluation_report

    model, collator = load_bundle(checkpoint, device)
    examples, rows = prepare_split(
        root, "test", model, collator, checkpoint.parent / "transcripts", checkpoint / "whisper", reuse,
    )
    predictions = []
    with torch.inference_mode():
        for batch in torch.utils.data.DataLoader(rows, batch_size=16, collate_fn=collator):
            inputs = {k: v.to(model.device) for k, v in batch.items() if k != "labels"}
            predictions.append(model(**inputs).logits.cpu())
    logits = torch.cat(predictions)
    report = evaluation_report(examples, logits.argmax(1).numpy(), ASR_MODEL)
    report.update(
        recipe=model.config.recipe,
        audio_segments=model.config.audio_segments,
        partner_turns=model.config.partner_turns,
        whisper_revision=model.config.whisper_revision,
        test_loss=F.cross_entropy(logits, torch.tensor([row.label for row in examples])).item(),
    )
    return examples, report


def train_standalone(args, root, device):
    from emotion_model import create_trainer, train_and_save_best, write_report
    from training_plots import save_training_plots

    set_seed(SEED)
    model, tokenizer = build_model(args.dropout)
    config = model.config
    model.to(device)
    snapshot = whisper_snapshot(model.config.whisper_revision)
    collator = DialogueCollator(tokenizer, model.config.max_audio_samples)
    examples, datasets = {}, {}
    for split in ("train", "validation"):
        examples[split], datasets[split] = prepare_split(
            root, split, model, collator, args.output_dir / "transcripts", snapshot, args.whisper_transcripts,
        )

    extra = sum(len(row["aux_only"]) for row in datasets["train"])
    total = len(datasets["train"]) + extra
    print(f"Training with {len(datasets['train'])} four-class targets and {total} clips for VAD and votes.", flush=True)

    # The new fusion and dialogue layers learn faster than the pretrained language model.
    head = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("text_encoder.")]
    text_lr = args.learning_rate / 20
    weight_decay = 0.01
    optimizer = torch.optim.AdamW([
        {"params": head, "lr": args.learning_rate},
        {"params": [p for p in model.text_encoder.parameters() if p.requires_grad], "lr": text_lr},
    ], weight_decay=weight_decay)
    trainer = create_trainer(
        args, device, model, datasets["train"], datasets["validation"],
        tokenizer=tokenizer, collator=collator, optimizer=optimizer,
    )
    selection = train_and_save_best(trainer, args.output_dir)
    checkpoint = args.output_dir / "model"
    bundle_whisper(snapshot, checkpoint)
    history = trainer.state.log_history
    warmup_ratio = trainer.args.warmup_ratio
    del trainer, optimizer, head, model, datasets
    examples["test"], report = evaluate_standalone(root, checkpoint, device, args.whisper_transcripts)
    report.update(selection)
    report.update(
        vad_weight=config.vad_weight, vad_utterances=total, trainable_text_layers=config.trainable_text_layers,
        vote_weight=config.vote_weight, vote_categories=VOTE_CATEGORIES, vote_utterances=total,
        auxiliary_only_utterances=extra, ema_decay=config.ema_decay,
        learning_rate=args.learning_rate, text_learning_rate=text_lr, dropout=args.dropout,
        warmup_ratio=warmup_ratio, context_dropout=config.context_dropout, weight_decay=weight_decay,
        hidden_size=config.hidden_size, label_smoothing=config.label_smoothing,
        audio_encoder=EMOTION_ENCODER, audio_encoder_revision=EMOTION_REVISION,
        text_encoder=TEXT_MODEL, text_encoder_revision=TEXT_REVISION,
        splits={key: {"sessions": SESSIONS[key], **summarize(rows)} for key, rows in examples.items()},
    )
    write_report(args.output_dir / "metrics.json", report)
    save_training_plots(args.output_dir, history, report)


class StandaloneRecognizer:
    def __init__(self, checkpoint, device):
        self.model, self.collator = load_bundle(checkpoint, device)
        self.asr, _ = load_whisper(device, self.model.config.whisper_revision, snapshot=checkpoint / "whisper")

    @torch.inference_mode()
    def recognize(self, audio, *, previous=(), older=(), partner=()):
        history = [*older, *previous][-LONG_HISTORY_TURNS:]
        waveforms = [load_waveform(path) for path in (audio, *reversed(history))]
        if not waveforms[0].any():
            return "", None
        partner_audio = [load_waveform(p) for p in partner[-LONG_HISTORY_TURNS:]]
        levels = [acoustic_measurements(waveform)[0] for waveform in partner_audio]
        acoustic = prosody_features(acoustic_measurements(waveforms[0]), levels)
        same_end = len(waveforms)
        waveforms.extend(partner_audio[::-1][:self.model.config.partner_turns])
        vectors = self.model.encode_audio(waveforms, self.collator)
        turns = []
        for waveform, vector in zip(waveforms, vectors, strict=True):
            result = self.asr({"array": waveform, "sampling_rate": SAMPLE_RATE}, generate_kwargs=GENERATE_KWARGS)
            turns.append((clean_text(result["text"]), vector))
        batch = self.collator([{
            "turns": turns[:same_end], "partners": turns[same_end:],
            "recent": min(len(previous), HISTORY_TURNS), "prosody": acoustic,
        }])
        logits = self.model(**{k: v.to(self.model.device) for k, v in batch.items()}).logits[0]
        return turns[0][0], logits.softmax(dim=-1).tolist()
