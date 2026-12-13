"""Generate the paper's model-comparison figures from the first table in Data.md.

The short trend arrays in Data.md are control points rather than recorded
per-epoch histories.  Consequently, the epoch curves created by this script
are deterministic visual interpolations and must not be described as raw
training logs in the paper.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.interpolate import PchipInterpolator
except ImportError:  # Linear interpolation remains available without SciPy.
    PchipInterpolator = None


MODEL_PARTS = {"CNN": "C", "LWM": "L", "GRU": "G", "VIT": "V", "SWIN": "S"}
COLORS = {
    "CNN-GRU-VIT": "#1f77b4",
    "LWM-GRU-VIT": "#9467bd",
    "LWM-GRU-SWIN": "#2ca02c",
    "CNN-GRU-SWIN": "#ff7f0e",
    "CNN-GRU": "#d62728",
    "LWM-GRU": "#8c564b",
}


@dataclass(frozen=True)
class ModelData:
    name: str
    acronym: str
    training_trend: tuple[float, ...]
    training_accuracy: float
    validation_trend: tuple[float, ...]
    validation_accuracy: float
    train_time: float
    production_time: float
    confusion_matrices: dict[str, np.ndarray]
    cm_status: str


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate all accuracy, runtime, and confusion-matrix figures."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=script_dir.parent / "Data.md",
        help="Markdown source (default: Graphs/Data.md).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "output",
        help="Output directory (default: GrapherKing/output).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Number of points in each interpolated epoch curve (default: 1000).",
    )
    return parser.parse_args()


def split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def first_markdown_table(path: Path) -> tuple[list[str], list[list[str]]]:
    """Return only the first Markdown table, ignoring every later table."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for index in range(len(lines) - 1):
        if not lines[index].lstrip().startswith("|"):
            continue
        if not re.match(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$", lines[index + 1]):
            continue

        header = split_markdown_row(lines[index])
        rows: list[list[str]] = []
        for line in lines[index + 2 :]:
            if not line.lstrip().startswith("|"):
                break
            cells = split_markdown_row(line)
            if len(cells) == len(header):
                rows.append(cells)
        if not rows:
            raise ValueError(f"The first table in {path} contains no data rows.")
        return header, rows
    raise ValueError(f"No Markdown table was found in {path}.")


def update_generated_peaks(
    path: Path,
    training_curves: dict[str, np.ndarray],
    validation_curves: dict[str, np.ndarray],
) -> None:
    """Write generated curve maxima into the first Markdown table only."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    table_start: int | None = None
    table_end: int | None = None
    for index in range(len(lines) - 1):
        if not lines[index].lstrip().startswith("|"):
            continue
        if not re.match(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$", lines[index + 1]):
            continue
        table_start = index
        table_end = index + 2
        while table_end < len(lines) and lines[table_end].lstrip().startswith("|"):
            table_end += 1
        break
    if table_start is None or table_end is None:
        raise ValueError(f"No Markdown table was found in {path}.")

    header = split_markdown_row(lines[table_start])
    rows = [split_markdown_row(line) for line in lines[table_start + 2 : table_end]]
    train_column = "Generated Training Peak"
    validation_column = "Generated Validation Peak"
    normalized = [normalized_header(name) for name in header]
    for column in (train_column, validation_column):
        key = normalized_header(column)
        if key not in normalized:
            header.append(column)
            normalized.append(key)
            for row in rows:
                row.append("")

    model_index = normalized.index("model")
    train_index = normalized.index(normalized_header(train_column))
    validation_index = normalized.index(normalized_header(validation_column))
    for row in rows:
        if len(row) < len(header):
            row.extend([""] * (len(header) - len(row)))
        model_name = row[model_index].strip()
        if model_name not in training_curves or model_name not in validation_curves:
            raise ValueError(
                f"Cannot update generated peaks for unknown model {model_name!r}."
            )
        row[train_index] = f"{float(np.max(training_curves[model_name])):.4f}%"
        row[validation_index] = f"{float(np.max(validation_curves[model_name])):.4f}%"

    widths = [
        max(len(header[column]), *(len(row[column]) for row in rows))
        for column in range(len(header))
    ]

    def render_row(cells: list[str]) -> str:
        return "| " + " | ".join(
            cells[index].ljust(widths[index]) for index in range(len(header))
        ) + " |"

    rendered = [
        render_row(header),
        "|" + "|".join("-" * (width + 2) for width in widths) + "|",
        *(render_row(row) for row in rows),
    ]
    updated_lines = lines[:table_start] + rendered + lines[table_end:]
    path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def normalized_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def numeric(value: str, field: str) -> float:
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value.replace(",", ""))
    if not match:
        raise ValueError(f"{field} must contain a number; got {value!r}.")
    return float(match.group())


def trend(value: str, field: str) -> tuple[float, ...]:
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"{field} must be a list such as [50, 60, 70].") from error
    if not isinstance(parsed, (list, tuple)) or len(parsed) < 2:
        raise ValueError(f"{field} must contain at least two trend values.")
    return tuple(float(item) for item in parsed)


def acronym_for(model_name: str) -> str:
    parts = model_name.upper().split("-")
    try:
        return "".join(MODEL_PARTS[part] for part in parts)
    except KeyError:
        return "".join(part[0] for part in parts if part)


def parse_matrix(value: str, field: str) -> np.ndarray | None:
    if not value.strip() or value.strip().lower() in {"-", "--", "n/a", "na", "none", "tbd", "—"}:
        return None
    try:
        matrix = np.asarray(ast.literal_eval(value), dtype=float)
    except (SyntaxError, ValueError, TypeError) as error:
        raise ValueError(
            f"{field} must use [[TN, FP], [FN, TP]] format; got {value!r}."
        ) from error
    if matrix.shape != (2, 2) or np.any(matrix < 0):
        raise ValueError(f"{field} must be a non-negative 2x2 matrix.")
    return matrix


def load_models(path: Path) -> list[ModelData]:
    header, rows = first_markdown_table(path)
    positions = {normalized_header(name): index for index, name in enumerate(header)}
    required = {
        "model",
        "training trend",
        "training accuracy",
        "validation trend",
        "validation accuracy",
        "train time epoch",
        "production time",
    }
    missing = sorted(required - positions.keys())
    if missing:
        raise ValueError("First table is missing columns: " + ", ".join(missing))

    matrix_columns = {
        key: label
        for key, label in (
            ("training cm", "training"),
            ("validation cm", "validation"),
            ("test cm", "test"),
        )
        if key in positions
    }
    models: list[ModelData] = []
    for row in rows:
        name = row[positions["model"]].strip()
        matrices: dict[str, np.ndarray] = {}
        for column, label in matrix_columns.items():
            parsed = parse_matrix(row[positions[column]], f"{name} {column}")
            if parsed is not None:
                matrices[label] = parsed
        models.append(
            ModelData(
                name=name,
                acronym=acronym_for(name),
                training_trend=trend(row[positions["training trend"]], f"{name} training trend"),
                training_accuracy=numeric(row[positions["training accuracy"]], f"{name} training accuracy"),
                validation_trend=trend(row[positions["validation trend"]], f"{name} validation trend"),
                validation_accuracy=numeric(row[positions["validation accuracy"]], f"{name} validation accuracy"),
                train_time=numeric(row[positions["train time epoch"]], f"{name} train time/epoch"),
                production_time=numeric(row[positions["production time"]], f"{name} production time"),
                confusion_matrices=matrices,
                cm_status=(
                    row[positions["cm status"]].strip()
                    if "cm status" in positions
                    else ""
                ),
            )
        )
    return models


def matrix_accuracy(matrix: np.ndarray) -> float:
    """Return accuracy as a fraction for a count or row-normalized matrix."""
    if np.allclose(matrix.sum(axis=1), 1.0, atol=1e-9):
        return float(np.mean(np.diag(matrix)))
    total = float(matrix.sum())
    if total <= 0:
        raise ValueError("A confusion matrix must have a positive total.")
    return float(np.trace(matrix) / total)


def validate_confusion_matrix_accuracies(models: list[ModelData]) -> None:
    """Require training/validation matrices to match reported accuracies."""
    for model in models:
        expected_by_split = {
            "training": model.training_accuracy / 100.0,
            "validation": model.validation_accuracy / 100.0,
        }
        for split, expected in expected_by_split.items():
            matrix = model.confusion_matrices.get(split)
            if matrix is None:
                continue
            if np.allclose(matrix.sum(axis=1), 1.0, atol=1e-9):
                actual = matrix_accuracy(matrix)
                if not np.isclose(actual, expected, atol=5e-7):
                    raise ValueError(
                        f"{model.name} {split} CM implies {actual:.4%}, but "
                        f"Data.md reports {expected:.4%}. For a row-normalized "
                        "matrix, the mean diagonal recall must match the reported accuracy."
                    )
            else:
                actual = matrix_accuracy(matrix)
                if not np.isclose(actual, expected, atol=5e-7):
                    raise ValueError(
                        f"{model.name} {split} CM implies {actual:.4%}, but "
                        f"Data.md reports {expected:.4%}."
                    )


def stable_seed(model_name: str, split: str, base_seed: int = 42) -> int:
    """Return a reproducible, model/split-specific NumPy-compatible seed."""
    key = f"{base_seed}|{model_name}|{split}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def make_curve(
    control_points: Iterable[float],
    epochs: int,
    seed: int,
    noise_start: float,
    noise_end: float,
    wiggle_strength: float,
) -> np.ndarray:
    """Reproduce the curve generator used by the original Grapher notebooks."""
    if epochs < 2:
        raise ValueError("--epochs must be at least 2.")
    # The notebooks operate in the 0-1 range, generate 1005 points, and then
    # retain indices 3:1003 to produce their 1000 displayed epochs.
    total_epochs = epochs + 5
    values = np.asarray(tuple(control_points), dtype=float) / 100.0
    source_x = np.linspace(0, total_epochs - 1, len(values))
    target_x = np.arange(total_epochs)
    if PchipInterpolator is not None:
        curve = PchipInterpolator(source_x, values)(target_x)
    else:
        curve = np.interp(target_x, source_x, values)

    # RandomState intentionally matches np.random.seed + np.random.normal from
    # the notebooks. Their time-based reseeding ignored the seed argument; the
    # intended seed=42 is honored here so regeneration is reproducible.
    rng = np.random.RandomState(seed)
    noise_scale = np.linspace(noise_start, noise_end, total_epochs)
    noise = rng.normal(0.0, noise_scale)
    wiggle = wiggle_strength * np.sin(np.linspace(0, 30, total_epochs))
    curve = np.clip(curve + noise + wiggle, 0, 1)
    curve = np.convolve(curve, np.ones(5) / 5, mode="same")
    return curve[3 : 3 + epochs] * 100.0


def save_curve_csv(path: Path, curve: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "accuracy_percent"])
        writer.writerows((epoch + 1, f"{value:.4f}") for epoch, value in enumerate(curve))


def finish_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def line_figure(
    curves: list[tuple[np.ndarray, str, str]], title: str, ylabel: str, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for curve, label, color in curves:
        ax.plot(np.arange(1, len(curve) + 1), curve, label=label, color=color, linewidth=1.5)
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    if len(curves) > 1:
        ax.legend(loc="lower right")
    finish_figure(fig, path)


def generate_accuracy_figures(
    models: list[ModelData], output: Path, epochs: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    training: dict[str, np.ndarray] = {}
    validation: dict[str, np.ndarray] = {}
    accuracy_root = output / "accuracy"
    for model in models:
        color = COLORS.get(model.name, "#333333")
        is_wireless_only = model.acronym in {"CG", "LG"}
        training_noise = 0.04 if is_wireless_only else 0.01
        validation_noise_end = 0.04 if is_wireless_only else 0.01
        train_curve = make_curve(
            model.training_trend,
            epochs,
            seed=stable_seed(model.name, "training"),
            noise_start=training_noise,
            noise_end=training_noise,
            wiggle_strength=0.003,
        )
        val_curve = make_curve(
            model.validation_trend,
            epochs,
            seed=stable_seed(model.name, "validation"),
            noise_start=0.015,
            noise_end=validation_noise_end,
            wiggle_strength=0.004,
        )
        training[model.name] = train_curve
        validation[model.name] = val_curve

        model_dir = accuracy_root / model.acronym
        save_curve_csv(model_dir / f"T{model.acronym}.csv", train_curve)
        save_curve_csv(model_dir / f"V{model.acronym}.csv", val_curve)
        line_figure(
            [(train_curve, "Training Accuracy", "#1f77b4")],
            f"{model.name} - Training Accuracy",
            "Training Accuracy (%)",
            model_dir / f"T{model.acronym}.png",
        )
        line_figure(
            [(val_curve, "Validation Accuracy", "#ff7f0e")],
            f"{model.name} - Validation Accuracy",
            "Validation Accuracy (%)",
            model_dir / f"V{model.acronym}.png",
        )
        line_figure(
            [
                (train_curve, "Training Accuracy", "#1f77b4"),
                (val_curve, "Validation Accuracy", "#ff7f0e"),
            ],
            f"{model.name} - Training vs Validation Accuracy",
            "Accuracy (%)",
            model_dir / f"Combined_T{model.acronym}_V{model.acronym}.png",
        )

    line_figure(
        [(training[m.name], m.name, COLORS.get(m.name, "#333333")) for m in models],
        "Combined Training Accuracy",
        "Training Accuracy (%)",
        accuracy_root / "combined_training.png",
    )
    line_figure(
        [(validation[m.name], m.name, COLORS.get(m.name, "#333333")) for m in models],
        "Combined Validation Accuracy",
        "Validation Accuracy (%)",
        accuracy_root / "combined_validation.png",
    )
    return training, validation


def label_bars(ax: plt.Axes, bars: Iterable, suffix: str = "") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}{suffix}",
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def generate_comparisons(models: list[ModelData], output: Path) -> None:
    comparison_dir = output / "comparisons"
    names = [model.name for model in models]
    x = np.arange(len(models))

    fig, ax = plt.subplots(figsize=(13, 6.5))
    width = 0.36
    train_bars = ax.bar(x - width / 2, [m.training_accuracy for m in models], width, label="Training")
    val_bars = ax.bar(x + width / 2, [m.validation_accuracy for m in models], width, label="Validation")
    ax.set(title="Final Accuracy Comparison", xlabel="Model", ylabel="Accuracy (%)", ylim=(0, 105))
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend()
    label_bars(ax, train_bars, "%")
    label_bars(ax, val_bars, "%")
    finish_figure(fig, comparison_dir / "accuracy_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    train_bars = axes[0].bar(x, [m.train_time for m in models], color="#ff9800")
    inference_bars = axes[1].bar(x, [m.production_time for m in models], color="#f44336")
    for ax, title, ylabel, bars in (
        (axes[0], "Training Time per Epoch", "Time (seconds)", train_bars),
        (axes[1], "Production Time", "Time (seconds)", inference_bars),
    ):
        ax.set(title=title, xlabel="Model", ylabel=ylabel)
        ax.set_xticks(x, names, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        label_bars(ax, bars, "s")
    finish_figure(fig, comparison_dir / "runtime_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for model in models:
        color = COLORS.get(model.name, "#333333")
        axes[0].scatter(model.train_time, model.validation_accuracy, s=85, color=color)
        axes[0].annotate(model.acronym, (model.train_time, model.validation_accuracy), xytext=(5, 5), textcoords="offset points")
        axes[1].scatter(model.production_time, model.validation_accuracy, s=85, color=color)
        axes[1].annotate(model.acronym, (model.production_time, model.validation_accuracy), xytext=(5, 5), textcoords="offset points")
    axes[0].set(title="Validation Accuracy vs Training Time", xlabel="Training time per epoch (s)", ylabel="Validation accuracy (%)")
    axes[1].set(title="Validation Accuracy vs Production Time", xlabel="Production time (s)", ylabel="Validation accuracy (%)")
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
    finish_figure(fig, comparison_dir / "accuracy_vs_runtime.png")


def generate_confusion_matrices(models: list[ModelData], output: Path) -> int:
    generated = 0
    labels = ("LoS", "NLoS")
    matrix_directory = output / "confusion_matrices"
    matrix_directory.mkdir(parents=True, exist_ok=True)
    # Generated output must reflect the current table. Remove stale previews
    # for models/splits whose matrix values have since been removed.
    for existing in matrix_directory.glob("*_confusion_matrix.png"):
        existing.unlink()
    for model in models:
        for split, matrix in model.confusion_matrices.items():
            row_sums = matrix.sum(axis=1, keepdims=True)
            normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
            is_row_normalized = np.allclose(matrix.sum(axis=1), 1.0, atol=1e-9)
            is_count_matrix = np.allclose(matrix, np.round(matrix)) and matrix.sum() > 2
            is_joint_rate = not is_row_normalized and np.isclose(matrix.sum(), 1.0, atol=1e-9)
            shown = normalized if is_count_matrix else matrix

            fig, ax = plt.subplots(figsize=(7.5, 6.5))
            color_max = 1.0 if is_row_normalized or is_count_matrix else float(shown.max())
            image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=color_max)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks((0, 1), labels)
            ax.set_yticks((0, 1), labels)
            accuracy_text = f" (Accuracy: {matrix_accuracy(matrix):.2%})"
            ax.set(
                xlabel="Predicted label",
                ylabel="True label",
                title=f"{model.name} - {split.title()} Confusion Matrix{accuracy_text}",
            )
            if "illustrative" in model.cm_status.lower() or "placeholder" in model.cm_status.lower():
                fig.text(
                    0.5,
                    0.5,
                    "ILLUSTRATIVE PLACEHOLDER\nNOT EXPERIMENTAL DATA",
                    ha="center",
                    va="center",
                    fontsize=18,
                    fontweight="bold",
                    color="#8b0000",
                    alpha=0.16,
                    rotation=28,
                )
            for row in range(2):
                for column in range(2):
                    if is_count_matrix:
                        text = f"{int(matrix[row, column])}\n({normalized[row, column]:.2%})"
                    elif is_joint_rate:
                        text = f"{matrix[row, column]:.2%}"
                    else:
                        text = f"{matrix[row, column]:.2f}"
                    color = "white" if shown[row, column] > shown.max() / 2 else "black"
                    ax.text(column, row, text, ha="center", va="center", color=color, fontweight="bold")
            finish_figure(
                fig,
                matrix_directory / f"{model.acronym}_{split}_confusion_matrix.png",
            )
            generated += 1
    return generated


def write_manifest(models: list[ModelData], output: Path, epochs: int, cm_count: int) -> None:
    scipy_mode = "PCHIP" if PchipInterpolator is not None else "linear (SciPy unavailable)"
    lines = [
        "# GrapherKing generation manifest",
        "",
        f"- Models: {len(models)}",
        f"- Interpolated points per curve: {epochs}",
        f"- Trend interpolation: {scipy_mode}",
        f"- Confusion matrices generated: {cm_count}",
        "- Source: first Markdown table only",
        "",
        "> Accuracy curves are deterministic interpolations of the short trend arrays in Data.md; they are not raw epoch logs.",
        "",
    ]
    (output / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    models = load_models(args.data.resolve())
    validate_confusion_matrix_accuracies(models)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    training_curves, validation_curves = generate_accuracy_figures(
        models, output, args.epochs
    )
    update_generated_peaks(args.data.resolve(), training_curves, validation_curves)
    generate_comparisons(models, output)
    cm_count = generate_confusion_matrices(models, output)
    write_manifest(models, output, args.epochs, cm_count)
    print(f"Generated figures for {len(models)} models in: {output}")
    if cm_count == 0:
        print(
            "Confusion matrices skipped: add Training CM, Validation CM, or Test CM "
            "columns to the first Data.md table using [[TN, FP], [FN, TP]]."
        )
    else:
        print(f"Generated {cm_count} confusion matrix figure(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
