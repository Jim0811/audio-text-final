import argparse
import json
import math
from pathlib import Path

from iemocap_data import SESSIONS, find_dataset, load_split, summarize


PROJECT = Path(__file__).resolve().parent
RUN = PROJECT / "runs" / "cross_attention"


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected an integer of at least 1")
    return number


def dropout_probability(value):
    probability = float(value)
    if not 0 <= probability < 1:
        raise argparse.ArgumentTypeError("Expected dropout in [0, 1)")
    return probability


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite number greater than zero")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description="Four-class English speech emotion recognition")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Check dataset files and print split counts")
    train = commands.add_parser("train", help="Train an audio and text emotion classifier")
    predict = commands.add_parser("predict", help="Recognize emotion from one audio clip")
    evaluate = commands.add_parser("evaluate-audio", help="Evaluate the speech emotion pipeline on Session5")
    context = commands.add_parser("evaluate-context", help="Compare single-utterance and causal dialogue inference")
    prepare = commands.add_parser("prepare-whisper", help="Cache local Whisper transcripts for all data splits")
    plot = commands.add_parser("plot", help="Draw charts from an existing training run")

    for command in (inspect, train, evaluate, prepare, context):
        command.add_argument("--dataset", type=Path, default=PROJECT, help="Path to the IEMOCAP release")
    for command in (train, predict, evaluate, prepare, context):
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    evaluate.add_argument("--checkpoint", type=Path, default=RUN / "model")
    context.add_argument("--split", choices=("validation", "test"), default="test")
    predict.add_argument("--checkpoint", type=Path)
    predict.add_argument("--context", action="store_true", help="Use adjusted emotion-transfer scores")
    predict.add_argument("--previous", type=Path, nargs="+", help="Recent clips by the same speaker, oldest first")

    train.add_argument("--recipe", choices=("baseline", "emotion-transfer", "emotion-lora", "context-transformer"),
                       default="baseline")
    train.add_argument("--output-dir", type=Path)
    train.add_argument("--epochs", type=positive_integer)
    train.add_argument("--batch-size", type=positive_integer)
    train.add_argument("--fusion", choices=("cross_attention", "concat"),
                       help="Fuse token and frame sequences with attention, or concatenate pooled audio and text")
    train.add_argument("--learning-rate", type=positive_float,
                       help="Optimizer learning rate; use 2e-5 for comparison to the original runs")
    train.add_argument("--whisper-transcripts", type=Path,
                       help="Whisper cache. Context training uses Whisper only, other recipes mix in official text")
    train.add_argument("--dropout", type=dropout_probability,
                       help="Dropout in the context transformer (0.2) or fusion classifier (0.1)")
    train.add_argument("--text-dropout", type=dropout_probability, default=0.0,
                       help="Probability of omitting a whole transcript during training (default: 0.0)")
    train.add_argument("--early-stopping-patience", type=positive_integer,
                       help="Stop after this many epochs without improvement on the recipe's validation metric")
    predict.add_argument("audio", type=Path, help="One English utterance in WAV or FLAC format")
    prepare.add_argument("--output", type=Path, default=PROJECT / "runs" / "whisper_transcripts.jsonl")
    prepare.add_argument("--reuse", type=Path, help="Import a compatible existing transcript cache")
    prepare.add_argument("--batch-size", type=positive_integer, default=16)
    plot.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.command == "predict":
        if args.previous:
            args.context = True
        if args.checkpoint is None:
            args.checkpoint = PROJECT / "runs/emotion-transfer/model" if args.context else RUN / "model"
    if args.command == "train":
        defaults = dict(output_dir=RUN, epochs=4, fusion="cross_attention", learning_rate=2e-1,
                        batch_size=8, dropout=0.1)
        if args.recipe in ("emotion-transfer", "emotion-lora", "context-transformer"):
            defaults.update(output_dir=PROJECT / "runs" / args.recipe, epochs=12, fusion="concat",
                            learning_rate=3e-4, early_stopping_patience=3,
                            whisper_transcripts=PROJECT / "runs/whisper_transcripts.jsonl")
        if args.recipe in ("emotion-lora", "context-transformer"):
            if args.fusion not in (None, "concat"):
                parser.error(f"{args.recipe} uses the existing concat checkpoint and requires --fusion concat")
        if args.recipe == "emotion-lora":
            defaults.update(epochs=8, learning_rate=1e-4)
        if args.recipe == "context-transformer":
            if args.text_dropout:
                parser.error("context-transformer uses frozen utterance features and requires --text-dropout 0")
            defaults.update(epochs=16, batch_size=32, dropout=0.2, early_stopping_patience=5)
        for key, value in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    return parser, args


def main():
    parser, args = parse_args()
    try:
        if args.command == "plot":
            from training_plots import plot_saved_run

            plot_saved_run(args.run_dir)
            return

        if args.command != "predict":
            root = find_dataset(args.dataset)

        if args.command == "inspect":
            report = {
                split: {"sessions": sessions, **summarize(load_split(root, split))}
                for split, sessions in SESSIONS.items()
            }
            print(json.dumps({"dataset": str(root), "splits": report}, indent=2))
            return

        import emotion_model

        if args.command == "evaluate-context":
            from dialogue_context import evaluate_context

            evaluate_context(root, args.split, emotion_model.select_device(args.device))
        elif args.command == "prepare-whisper":
            from whisper_transcripts import prepare_transcripts

            prepare_transcripts(root, args.output, args.reuse, emotion_model.select_device(args.device), args.batch_size)
        elif args.command == "train":
            emotion_model.train(args, root)
        elif args.command == "predict":
            emotion_model.predict(args)
        else:
            emotion_model.evaluate_audio(args, root)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing dependency: {exc.name}. See README.md for installation.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
