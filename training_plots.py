import json

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def save_curve(path, title, ylabel, series, *, percent=False):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for label, points, color in series:
        epochs, values = zip(*points)
        ax.plot(epochs, values, marker="o", linewidth=2, color=color, label=label)
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_confusion_matrix(ax, matrix):
    counts = matrix["counts"]
    rows = matrix["actual_rows"]
    columns = [label.replace("_", " ") for label in matrix["predicted_columns"]]
    image = ax.imshow(counts, cmap="Blues", vmin=0)
    ax.set(xlabel="Predicted emotion", ylabel="Actual emotion")
    ax.set_xticks(range(len(columns)), labels=columns)
    ax.set_yticks(range(len(rows)), labels=rows)
    threshold = image.norm.vmax / 2
    for y, row in enumerate(counts):
        for x, count in enumerate(row):
            ax.text(x, y, str(count), ha="center", va="center",
                    color="white" if count > threshold else "#172d44")
    return image


def save_confusion_matrix(path, report):
    sessions = ", ".join(map(str, report["test_sessions"]))

    fig, ax = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    image = draw_confusion_matrix(ax, report["confusion_matrix"])
    ax.set_title(f"Session {sessions} · Audio + Whisper · Accuracy {report['accuracy']:.2%}", fontsize=11)
    fig.suptitle("Test confusion matrix", fontsize=16)
    fig.colorbar(image, ax=ax, label="Utterances", shrink=0.8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_training_plots(run_dir, history, report):
    training_loss = "train_ce" if report.get("recipe") == "standalone-vad" else "loss"
    points = {
        key: [(row["epoch"], row[key]) for row in history if "epoch" in row and key in row]
        for key in ("eval_accuracy", training_loss, "eval_loss")
    }
    missing = [key for key, values in points.items() if not values]
    if missing:
        raise ValueError(f"Training history is missing: {', '.join(missing)}")

    save_curve(run_dir / "accuracy.png", "Validation accuracy", "Accuracy",
               [("Validation", points["eval_accuracy"], "#245b9e")], percent=True)
    save_curve(run_dir / "loss.png", "Training and validation loss", "Cross-entropy loss", [
        ("Training", points[training_loss], "#245b9e"),
        ("Validation", points["eval_loss"], "#a34b20"),
    ])
    save_confusion_matrix(run_dir / "confusion_matrix.png", report)
    print(f"Saved accuracy.png, loss.png and confusion_matrix.png to {run_dir}")


def plot_saved_run(run_dir):
    checkpoints = [
        state for state in (run_dir / "checkpoints").glob("checkpoint-*/trainer_state.json")
        if state.parent.name.removeprefix("checkpoint-").isdigit()
    ]
    if not checkpoints:
        raise FileNotFoundError(f"No trainer_state.json found under {run_dir / 'checkpoints'}")
    latest = max(checkpoints, key=lambda state: int(state.parent.name.removeprefix("checkpoint-")))
    history = json.loads(latest.read_text(encoding="utf-8"))["log_history"]
    report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    save_training_plots(run_dir, history, report)
