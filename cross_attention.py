import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    DistilBertConfig, DistilBertModel, PreTrainedModel, PretrainedConfig,
    Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from audio_input import SAMPLE_RATE, load_waveform


AUDIO_MODEL = "facebook/wav2vec2-base-960h"
# The wav2vec 2.0 convolutional stack needs 400 samples for its first frame.
MIN_AUDIO_SAMPLES = 400
FUSIONS = ("cross_attention", "concat")


def masked_mean(features, mask):
    keep = mask.unsqueeze(-1).to(features.dtype)
    return (features * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1)


class LoRAProjection(nn.Module):
    def __init__(self, projection, rank):
        super().__init__()
        self.base = projection
        options = {"device": projection.weight.device, "dtype": projection.weight.dtype}
        self.down = nn.Linear(projection.in_features, rank, bias=False, **options)
        self.up = nn.Linear(rank, projection.out_features, bias=False, **options)
        # A zero residual reproduces the parent checkpoint before the first update.
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs))


class CrossAttentionConfig(PretrainedConfig):
    model_type = "iemocap_cross_attention"

    def __init__(self, text_encoder_config=None, audio_encoder_config=None, attention_heads=8,
                 dropout=0.1, max_audio_samples=35 * SAMPLE_RATE, fusion="cross_attention",
                 emotion_transfer=False, audio_lora_rank=0, **kwargs):
        super().__init__(**kwargs)
        if fusion not in FUSIONS:
            raise ValueError(f"Unknown speech and text fusion: {fusion}")
        self.text_encoder_config = text_encoder_config or DistilBertConfig().to_dict()
        self.audio_encoder_config = audio_encoder_config or Wav2Vec2Config().to_dict()
        self.attention_heads = attention_heads
        self.dropout = dropout
        self.max_audio_samples = max_audio_samples
        self.fusion = fusion
        self.emotion_transfer = emotion_transfer
        self.audio_lora_rank = audio_lora_rank


class CrossAttentionClassifier(PreTrainedModel):
    config_class = CrossAttentionConfig

    def __init__(self, config, text_encoder=None, audio_encoder=None):
        super().__init__(config)
        self.text_encoder = text_encoder if text_encoder is not None else DistilBertModel(
            DistilBertConfig.from_dict(config.text_encoder_config),
        )
        self.audio_encoder = audio_encoder if audio_encoder is not None else Wav2Vec2Model(
            Wav2Vec2Config.from_dict(config.audio_encoder_config),
        )
        text_width = self.text_encoder.config.dim
        audio_width = self.audio_encoder.config.hidden_size
        if config.fusion == "concat":
            self.text_pool_norm = nn.LayerNorm(text_width)
            self.audio_pool_norm = nn.LayerNorm(audio_width)
            classifier_width = text_width + audio_width
        else:
            self.cross_attention = nn.MultiheadAttention(
                text_width, config.attention_heads, kdim=audio_width, vdim=audio_width,
                dropout=config.dropout, batch_first=True,
            )
            self.fusion_norm = nn.LayerNorm(text_width)
            classifier_width = text_width
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(classifier_width, config.num_labels)
        self.post_init()
        self.audio_encoder.requires_grad_(False).eval()
        if config.emotion_transfer:
            self.text_encoder.requires_grad_(False).eval()
        if config.audio_lora_rank:
            self.enable_audio_lora(config.audio_lora_rank)

    def enable_audio_lora(self, rank):
        layers = self.audio_encoder.encoder.layers
        for layer in layers[-2:]:
            for name in ("q_proj", "v_proj"):
                projection = getattr(layer.attention, name)
                setattr(layer.attention, name, LoRAProjection(projection, rank))
        self.config.audio_lora_rank = rank

    def train(self, mode=True):
        super().train(mode)
        self.audio_encoder.eval()
        if self.config.emotion_transfer:
            self.text_encoder.eval()
        return self

    def fused_features(self, input_ids, attention_mask, input_values, audio_attention_mask):
        words = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # With frozen weights autograd starts at the first trainable audio adapter.
        frames = self.audio_encoder(
            input_values=input_values, attention_mask=audio_attention_mask,
        ).last_hidden_state

        frame_lengths = audio_attention_mask.sum(dim=1)
        audio_config = self.audio_encoder.config
        for kernel, stride in zip(audio_config.conv_kernel, audio_config.conv_stride, strict=True):
            frame_lengths = (frame_lengths - kernel) // stride + 1
        padding = torch.arange(frames.size(1), device=frames.device) >= frame_lengths[:, None]

        if self.config.fusion == "concat":
            # The project's fine-tuned text classifier used the first (CLS) token.
            text_pool = words[:, 0] if self.config.emotion_transfer else masked_mean(words, attention_mask)
            text_vector = self.text_pool_norm(text_pool)
            audio_vector = self.audio_pool_norm(masked_mean(frames, ~padding))
            pooled = torch.cat((text_vector, audio_vector), dim=-1)
        else:
            attended, _ = self.cross_attention(words, frames, frames, key_padding_mask=padding, need_weights=False)
            fused = self.fusion_norm(words + self.dropout(attended))
            pooled = masked_mean(fused, attention_mask)
        return pooled

    def forward(self, input_ids, attention_mask, input_values, audio_attention_mask, labels=None):
        pooled = self.fused_features(input_ids, attention_mask, input_values, audio_attention_mask)
        logits = self.classifier(self.dropout(pooled))
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


class SpeechTextCollator:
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
        text_rows = [{key: row[key] for key in ("input_ids", "attention_mask")} for row in rows]
        text = self.tokenizer.pad(text_rows, padding=True, return_tensors="pt")
        audio = self.audio_inputs([load_waveform(row["audio"]) for row in rows])
        return {**text, **audio, "labels": torch.tensor([row["labels"] for row in rows])}
