from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re


LABELS = ("angry", "happy", "sad", "normal")
EMOTIONS = {"ang": 0, "hap": 1, "exc": 1, "sad": 2, "neu": 3}
VOTE_CATEGORIES = (
    "Anger", "Happiness", "Excited", "Sadness", "Neutral",
    "Frustration", "Surprise", "Fear", "Disgust", "Other",
)
SESSIONS = {"train": (1, 2, 3), "validation": (4,), "test": (5,)}
DATASET_NAME = "IEMOCAP_full_release"
ANNOTATION = re.compile(r"^\[[^\]]+\]\s+(\S+)\s+(\w+)\s+\[")
TRANSCRIPT = re.compile(r"^(\S+)\s+\[[^\]]+\]:\s*(.*)$")
CLIP_TIME = re.compile(r"^(\S+_([FM])\d+)\s+\[([\d.]+)\s*-\s*([\d.]+)\]")
NON_SPEECH = re.compile(r"\[[^\]]*\]")


@dataclass(frozen=True)
class Utterance:
    id: str
    label: int
    text: str
    audio: Path


@dataclass(frozen=True)
class DialogueClip:
    id: str
    audio: Path
    speaker: str
    start: float
    end: float


@dataclass(frozen=True)
class TrainingTarget:
    vad: tuple[float, ...]
    votes: tuple[float, ...]


def dialogue_clips(root, split):
    """Read timings for all recorded turns, including turns outside the four scored classes."""
    clips = []
    for number in SESSIONS[split]:
        session = root / f"Session{number}"
        for path in sorted((session / "dialog/transcriptions").glob("Ses*.txt")):
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                match = CLIP_TIME.match(line)
                if not match:
                    continue
                key, speaker, start, end = match.groups()
                audio = session / "sentences/wav" / path.stem / f"{key}.wav"
                if audio.is_file():
                    clips.append(DialogueClip(key, audio, speaker, float(start), float(end)))
    if not clips or len({clip.id for clip in clips}) != len(clips):
        raise ValueError(f"Missing or duplicate dialogue clips for {split}")
    return clips


def clean_text(text):
    text = " ".join(NON_SPEECH.sub(" ", text).split())
    return text if any(character.isalnum() for character in text) else ""


def find_dataset(path):
    path = path.resolve()
    for candidate in (path, path / DATASET_NAME, path / DATASET_NAME / DATASET_NAME):
        if all((candidate / f"Session{number}").is_dir() for number in range(1, 6)):
            return candidate
    raise ValueError(f"Expected IEMOCAP Session1–Session5 under {path}")


def vote_distribution(ballots):
    """Each annotator contributes one vote, divided evenly over their selections."""
    counts = Counter()
    for ballot in ballots:
        for category in ballot:
            counts[category] += 1.0 / len(ballot)
    return tuple(counts[category] / len(ballots) for category in VOTE_CATEGORIES)


def load_training_targets(root):
    """Read auxiliary annotations exclusively from the training sessions."""
    ratings = {}
    ballots = defaultdict(list)
    for number in SESSIONS["train"]:
        folder = root / f"Session{number}" / "dialog/EmoEvaluation"
        for path in sorted(folder.glob("Ses*.txt")):
            key = None
            for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                if line.startswith("C-"):
                    # Exclude free-text comments, including any emotion names mentioned there.
                    choices = line.partition(":")[2].partition("(")[0].split(";")
                    ballot = {choice.strip() for choice in choices if choice.strip()}
                    if not ballot:  # A few C- lines contain just a semicolon (abstention).
                        continue
                    if key is None or ballot.difference(VOTE_CATEGORIES):
                        raise ValueError(f"Invalid categorical annotation for {key} in {path}")
                    ballots[key].append(ballot)
                    continue
                match = ANNOTATION.match(line)
                if not match:
                    continue
                key = match[1]
                values, closing, _ = line[match.end():].partition("]")
                try:
                    scores = tuple(float(field) for field in values.split(","))
                except ValueError as exc:
                    raise ValueError(f"Invalid VAD ratings for {key} in {path}") from exc
                if not closing or len(scores) != 3 or not all(map(math.isfinite, scores)) or key in ratings:
                    raise ValueError(f"Missing, invalid or duplicate VAD ratings for {key} in {path}")
                ratings[key] = scores
    if missing := ratings.keys() - ballots.keys():
        raise ValueError(f"Missing categorical annotations for {len(missing)} clips, including {min(missing)}")
    return {
        key: TrainingTarget(scores, vote_distribution(ballots[key]))
        for key, scores in ratings.items()
    }


def load_split(root, split):
    examples = []
    seen = set()
    for number in SESSIONS[split]:
        session = root / f"Session{number}"
        annotation_files = sorted((session / "dialog/EmoEvaluation").glob("Ses*.txt"))
        if not annotation_files:
            raise ValueError(f"No emotion annotations in {session}")
        session_start = len(examples)
        for annotation in annotation_files:
            transcript = session / "dialog/transcriptions" / annotation.name
            texts = {}
            for line in transcript.read_text(encoding="utf-8-sig").splitlines():
                if match := TRANSCRIPT.match(line):
                    texts[match[1]] = clean_text(match[2])

            # Only the consensus rows have the timestamp, utterance and label fields.
            for line in annotation.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                match = ANNOTATION.match(line)
                if not match or match[2] not in EMOTIONS:
                    continue
                utterance, emotion = match.groups()
                if utterance in seen or utterance not in texts:
                    raise ValueError(f"Duplicate or missing transcript for {utterance} in {transcript}")
                audio = session / "sentences/wav" / annotation.stem / f"{utterance}.wav"
                if not audio.is_file():
                    raise FileNotFoundError(f"Missing utterance audio: {audio}")
                seen.add(utterance)
                examples.append(Utterance(utterance, EMOTIONS[emotion], texts[utterance], audio))
        if len(examples) == session_start:
            raise ValueError(f"No four-class utterances in {session}")
    return examples


def summarize(examples):
    counts = Counter(example.label for example in examples)
    return {
        "utterances": len(examples),
        "by_emotion": {label: counts[index] for index, label in enumerate(LABELS)},
        "empty_transcript": sum(not example.text for example in examples),
    }
