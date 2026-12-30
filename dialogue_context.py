from collections import defaultdict

import torch

from iemocap_data import dialogue_clips, load_split
from whisper_transcripts import cache_transcripts, read_transcripts


HISTORY_SECONDS = 25
HISTORY_TURNS = 3
LONG_HISTORY_SECONDS = 60
LONG_HISTORY_TURNS = 8
PARTNER_POSITION = 1 + HISTORY_TURNS + LONG_HISTORY_TURNS


def dialogue_positions(same_count, recent, partner_count):
    """Position zero is the target. Partner turns have a separate range of positions."""
    positions = [0]
    for rank in range(1, same_count + 1):
        positions.append(rank if rank <= recent else HISTORY_TURNS + rank)
    positions.extend(range(PARTNER_POSITION, PARTNER_POSITION + partner_count))
    return positions


def previous_turns(clips, *, seconds=HISTORY_SECONDS, limit=HISTORY_TURNS, partner=False):
    """Index completed turns of the same speaker or their partner, without labels."""
    groups = defaultdict(list)
    for clip in clips:
        groups[clip.audio.parent].append(clip)

    history = {}
    for group in groups.values():
        group.sort(key=lambda clip: (clip.end, clip.id))
        for current in group:
            past = [
                clip.id for clip in group
                if (clip.speaker != current.speaker) == partner
                and current.start - seconds < clip.end <= current.start
            ]
            history[current.id] = past[-limit:]
    return history


def prosody_features(measurement, partner_levels):
    """Normalize using fixed training-set scales. No partner means no contrast signal."""
    level, log_duration = measurement
    difference = level - sum(partner_levels) / len(partner_levels) if partner_levels else 0.0
    return torch.tensor(
        [(level + 35) / 7, difference / 7, (log_duration - 0.55) / 0.25], dtype=torch.float32,
    ).clamp(-2, 2)


def dialogue_prosody(partners, measurements):
    return {
        key: prosody_features(measurements[key], [measurements[other][0] for other in previous])
        for key, previous in partners.items()
    }


def prepare_dialogue(root, split, device, reuse, *, output, snapshot, revision):
    clips = dialogue_clips(root, split)
    history = previous_turns(clips)
    targets = load_split(root, split)
    if any(row.id not in history for row in targets):
        raise ValueError("Missing dialogue timestamps for a scored utterance")
    cache = output / f"{split}_whisper.jsonl"
    cache_transcripts(clips, cache, reuse, device, 32, snapshot=snapshot, revision=revision)
    records = read_transcripts(cache)

    # Process the labeled utterances first, followed by clips used only as context.
    by_id = {clip.id: clip for clip in clips}
    ordered = [by_id.pop(row.id) for row in targets] + list(by_id.values())
    return targets, history, ordered, records
