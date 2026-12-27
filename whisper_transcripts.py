import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import pipeline

from audio_input import SAMPLE_RATE, load_waveform
from iemocap_data import clean_text


ASR_MODEL = "openai/whisper-base"
CACHE_DIR = Path(__file__).resolve().parent / "runs" / ".hf-cache"
GENERATE_KWARGS = {"language": "en", "task": "transcribe"}
ASR_FILES = [
    "config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
    "special_tokens_map.json", "added_tokens.json",
]


def whisper_snapshot(revision=None):
    snapshot = None
    for cache in (CACHE_DIR, None):
        try:
            cached = Path(snapshot_download(ASR_MODEL, cache_dir=cache, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError:
            continue
        if (cached / "model.safetensors").is_file():
            snapshot = cached
            break
    if snapshot is None:
        snapshot = Path(snapshot_download(ASR_MODEL, cache_dir=CACHE_DIR, revision=revision, allow_patterns=ASR_FILES))
    return snapshot


def load_whisper(device, revision=None, *, snapshot=None):
    if snapshot is None:
        snapshot = whisper_snapshot(revision)
        revision = snapshot.name
    elif not (snapshot / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing bundled Whisper weights at {snapshot}")
    recognizer = pipeline(
        "automatic-speech-recognition", model=str(snapshot), device=device,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        chunk_length_s=25, model_kwargs={"use_safetensors": True},
    )
    return recognizer, revision or snapshot.name


def read_transcripts(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            row = json.loads(line)
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or not isinstance(row.get("text"), str) or not isinstance(row.get("revision"), str)
                    or not isinstance(row.get("has_audio"), bool) or row["id"] in records):
                raise ValueError(f"Invalid or duplicate Whisper transcript in {path} at line {number}")
            records[row["id"]] = row
    return records


def write_transcripts(path, records):
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            for row in records.values():
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def cache_transcripts(examples, output, reuse, device, batch_size, *, snapshot=None, revision=None):
    ids = {item.id for item in examples}
    records = read_transcripts(output) if output.exists() else {}
    if records.keys() - ids:
        raise ValueError(f"Existing transcript cache has utterances outside this dataset: {output}")
    if reuse is not None:
        for key, row in read_transcripts(reuse).items():
            if key in ids:
                records.setdefault(key, row)

    revisions = {row["revision"] for row in records.values()}
    if revision is not None:
        revisions.add(revision)
    if len(revisions) > 1:
        raise ValueError("Existing Whisper transcripts were produced by different model revisions")
    pending = [item for item in examples if item.id not in records]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_transcripts(output, records)
    print(f"Whisper transcripts: {len(records)}/{len(examples)} cached", flush=True)
    if pending:
        asr, revision = load_whisper(device, next(iter(revisions), None), snapshot=snapshot)
        for start in range(0, len(pending), batch_size):
            items = pending[start:start + batch_size]
            inputs = []
            active = []
            for item in items:
                waveform = load_waveform(item.audio)
                has_audio = bool(waveform.any())
                row = {"id": item.id, "revision": revision, "has_audio": has_audio, "text": ""}
                records[item.id] = row
                if has_audio:
                    inputs.append({"array": waveform, "sampling_rate": SAMPLE_RATE})
                    active.append(row)
            if inputs:
                results = asr(inputs, batch_size=batch_size, num_workers=0, generate_kwargs=GENERATE_KWARGS)
                for row, result in zip(active, results, strict=True):
                    row["text"] = clean_text(result["text"])
            write_transcripts(output, records)
            batch_number = start // batch_size + 1
            if batch_number == 1 or batch_number % 8 == 0 or len(records) == len(examples):
                print(f"Whisper transcripts: {len(records)}/{len(examples)}", flush=True)
    print(f"Saved Whisper transcripts to {output}", flush=True)
