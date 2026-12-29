import argparse
import json
import math
from pathlib import Path

from iemocap_data import LABELS, SESSIONS, find_dataset, load_split, summarize


PROJECT = Path(__file__).resolve().parent
RUN = PROJECT / "runs" / "standalone"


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
    parser = argparse.ArgumentParser(description="IEMOCAP four-class speech emotion recognition")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Check dataset files and print split counts")
    train = commands.add_parser("train", help="Train the standalone model")
    predict = commands.add_parser("predict", help="Recognize emotion from one audio clip")
    evaluate = commands.add_parser("evaluate-audio", help="Evaluate the model on Session 5")
    plot = commands.add_parser("plot", help="Draw charts from a standalone run")

    for command in (inspect, train, evaluate):
        command.add_argument("--dataset", type=Path, default=PROJECT, help="Path to the IEMOCAP release")
    for command in (train, predict, evaluate):
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    for command in (predict, evaluate):
        command.add_argument("--checkpoint", type=Path, default=RUN / "model")

    train.add_argument("--recipe", choices=("standalone", "standalone-vad"), default="standalone",
                       help="standalone-vad adds valence, activation and dominance supervision during training")
    train.add_argument("--output-dir", type=Path, help="Defaults to runs/<recipe>")
    train.add_argument("--epochs", type=positive_integer, default=12)
    train.add_argument("--batch-size", type=positive_integer, default=8)
    train.add_argument("--learning-rate", type=positive_float, default=2e-4)
    train.add_argument("--whisper-transcripts", type=Path, help="Optional compatible Whisper transcript cache")
    train.add_argument("--dropout", type=dropout_probability, default=0.2)
    train.add_argument("--early-stopping-patience", type=positive_integer, default=3)

    predict.add_argument("audio", type=Path, help="One English utterance in WAV or FLAC format")
    predict.add_argument("--previous", type=Path, nargs="+", default=(),
                         help="Same-speaker clips ending in the last 25 seconds, oldest first")
    predict.add_argument("--older", type=Path, nargs="+", default=(),
                         help="Same-speaker clips ending 25 to 60 seconds ago, oldest first")
    predict.add_argument("--partner", type=Path, nargs="+", default=(),
                         help="Partner clips ending in the last 60 seconds, oldest first")
    plot.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.command == "train" and args.output_dir is None:
        args.output_dir = PROJECT / "runs" / args.recipe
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

        from emotion_model import select_device, write_report
        from standalone import StandaloneRecognizer, evaluate_standalone, train_standalone

        device = select_device(args.device)
        if args.command == "train":
            output = args.output_dir
            # Allow retries while the run only contains its transcript cache.
            if output.exists() and (not output.is_dir() or set(output.iterdir()) - {output / "transcripts"}):
                raise ValueError(f"Training output already exists. Choose a new --output-dir: {output}")
            train_standalone(args, root, device)
        elif args.command == "evaluate-audio":
            _, report = evaluate_standalone(root, args.checkpoint, device)
            write_report(args.checkpoint.parent / "audio_metrics.json", report)
        else:
            if not args.audio.is_file():
                raise FileNotFoundError(f"Audio file not found: {args.audio}")
            recognizer = StandaloneRecognizer(args.checkpoint, device)
            transcript, probabilities = recognizer.recognize(
                args.audio, previous=args.previous, older=args.older, partner=args.partner,
            )
            result = {"transcript": transcript, "emotion": None, "scores": {}}
            if probabilities is not None:
                scores = dict(zip(LABELS, probabilities, strict=True))
                result.update(emotion=max(scores, key=scores.__getitem__), scores=scores)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing dependency: {exc.name}. See README.md for installation.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
