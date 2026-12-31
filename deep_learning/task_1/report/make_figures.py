"""Regenerates the Polish figures and numbers used by report.tex.

    PYTHONPATH=src:. .venv/bin/python report/make_figures.py curves | celeba | widerface | camera
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torchmetrics.functional.classification import binary_confusion_matrix

from face_analysis import celeba, config, widerface
from face_analysis.evaluation import denormalize, pick, predict
from face_analysis.inference import default_device, load_attribute_model
from face_analysis.plots import epoch_metrics
from face_analysis.training import metrics_path

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
FRAMES_DIR = REPORT_DIR / "camera_frames"
CLASS_NAMES = {"eyeglasses": ("brak okularów", "okulary"), "male": ("kobieta", "mężczyzna")}
TITLES = {"eyeglasses": "Eyeglasses (własna sieć)", "male": "Male (ResNet18)"}

plt.rcParams.update({"font.size": 9, "axes.grid": False})


def decimal_comma(value: float, _position: int) -> str:
    return f"{value:.2f}".replace(".", ",")


def save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_losses(ax: plt.Axes, history, best: int) -> None:
    epochs = history.index + 1
    ax.plot(epochs, history["train_loss"], "o-", markersize=3, label="zbiór treningowy")
    ax.plot(epochs, history["val_loss"], "o-", markersize=3, label="zbiór walidacyjny")
    ax.axvline(epochs[best], color="black", linestyle="--", linewidth=1, label="wybrany model")
    ax.set_xlabel("epoka")
    ax.set_ylabel("funkcja celu")
    ax.yaxis.set_major_formatter(decimal_comma)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def curves() -> None:
    columns = ["train_loss", "val_loss"]
    history = epoch_metrics(metrics_path("eyeglasses"), columns)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    plot_losses(ax, history, history["val_loss"].idxmin())
    save(fig, "eyeglasses_loss.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), layout="constrained")
    for ax, run, title in zip(axes, ("male_transfer", "male"), ("Etap 1: transfer learning", "Etap 2: fine tuning")):
        history = epoch_metrics(metrics_path(run), columns)
        plot_losses(ax, history, history["val_loss"].idxmin())
        ax.set_title(title)
    save(fig, "male_loss.png")

    history = epoch_metrics(metrics_path("detector"), [*columns, "val_map_50"])
    best = history["val_map_50"].idxmax()
    fig, (loss_ax, map_ax) = plt.subplots(1, 2, figsize=(8, 2.6), layout="constrained")
    plot_losses(loss_ax, history, best)
    map_ax.plot(history.index + 1, history["val_map_50"], "o-", markersize=3, color="tab:green",
                label="zbiór walidacyjny")
    map_ax.axvline(best + 1, color="black", linestyle="--", linewidth=1, label="wybrany model")
    map_ax.set_xlabel("epoka")
    map_ax.set_ylabel("mAP@0.5")
    map_ax.yaxis.set_major_formatter(decimal_comma)
    map_ax.grid(alpha=0.3)
    map_ax.legend(fontsize=8)
    save(fig, "detector_curves.png")

    macros = {"DetEpochs": len(history), "DetBestEpoch": best + 1,
              "DetBestMap": f"{history['val_map_50'][best]:.3f}".replace(".", "{,}")}
    text = "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items())
    (REPORT_DIR / "detector_numbers.tex").write_text(text)
    print(text)


def attribute_tests(dataset_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), layout="constrained")
    for ax, name in zip(axes, ("eyeglasses", "male")):
        spec = config.ATTRIBUTE_MODELS[name]
        if dataset_name == "celeba":
            dataset = celeba.load_split("test", spec, celeba.eval_transform(spec))
        else:
            dataset = widerface.WiderFaceCrops(widerface.load_test_faces(), name, celeba.face_transform(spec))
        model = load_attribute_model(name, default_device())
        probabilities, labels = predict(model, celeba.make_loader(dataset, shuffle=False))
        predictions = (probabilities >= 0.5).int()
        matrix = binary_confusion_matrix(predictions, labels)
        print(dataset_name, name, matrix.tolist())
        draw_confusion(ax, matrix, name)
        draw_examples(dataset, probabilities, predictions, labels, name, f"{dataset_name}_{name}_examples.png")
    save(fig, f"{dataset_name}_confusion.png")


def draw_confusion(ax: plt.Axes, matrix: torch.Tensor, name: str) -> None:
    shares = matrix / matrix.sum(dim=1, keepdim=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row in range(2):
        for column in range(2):
            share = f"{100 * shares[row, column]:.1f}%".replace(".", ",")
            ax.text(column, row, f"{int(matrix[row, column])}\n({share})", ha="center", va="center",
                    color="white" if shares[row, column] > 0.5 else "black", fontsize=10)
    ax.set_xticks([0, 1], CLASS_NAMES[name])
    ax.set_yticks([0, 1], CLASS_NAMES[name], rotation=90, va="center")
    ax.set_xlabel("predykcja")
    ax.set_ylabel("etykieta")
    ax.set_title(TITLES[name])


def draw_examples(dataset, probabilities, predictions, labels, name: str, output: str) -> None:
    generator = torch.Generator().manual_seed(config.SEED)
    correct = predictions == labels
    rows = {
        "poprawne": pick(correct & (labels == 1), generator) + pick(correct & (labels == 0), generator),
        "błędne": pick(~correct & (labels == 1), generator) + pick(~correct & (labels == 0), generator),
    }
    fig, axes = plt.subplots(2, 8, figsize=(10, 3.1), layout="constrained")
    for row_axes, (title, indices) in zip(axes, rows.items()):
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        row_axes[0].set_ylabel(title, fontweight="bold")
        for ax, index in zip(row_axes, indices):
            image = denormalize(dataset[index][0], config.ATTRIBUTE_MODELS[name])
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
            probability = f"{probabilities[index]:.2f}".replace(".", ",")
            ax.set_title(f"{CLASS_NAMES[name][labels[index]]}\np = {probability}", fontsize=8)
    save(fig, output)


def camera_figures() -> None:
    from skimage.feature import Cascade

    import camera
    from face_analysis.detector import CnnFaceDetector
    from face_analysis.inference import AttributePredictor

    paths = sorted(FRAMES_DIR.glob("*.png"))
    if not paths:
        raise SystemExit(f"No frames in {FRAMES_DIR}, run camera.py and press s to save some")
    device = default_device()
    predictors = [AttributePredictor(name, device) for name in camera.ATTRIBUTE_MODELS]
    cascade = Cascade(str(config.CASCADE_PATH))
    cnn = CnnFaceDetector(device)
    finders = {
        "cascade": lambda frame: camera.detect(frame, cascade),
        "cnn": lambda frame: cnn.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
    }
    results = {}
    for detector, find_faces in finders.items():
        for path in paths:
            frame = cv2.imread(str(path))
            boxes = find_faces(frame)
            labels = camera.describe(frame, boxes, predictors, config.FACE_BOX_GEOMETRY[detector])
            print(detector, path.name, boxes, labels)
            camera.draw(frame, boxes, labels)
            results[detector, path] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame_grid([[results["cnn", path] for path in paths[i:i + 3]] for i in range(0, len(paths), 3)], None,
               "camera_attributes.png")
    compared = paths[:4]
    frame_grid([[results[detector, path] for path in compared] for detector in finders],
               ["kaskadowy", "CNN"], "camera_detectors.png")


def frame_grid(rows: list[list], row_names: list[str] | None, output: str) -> None:
    n_columns = max(map(len, rows))
    fig, axes = plt.subplots(len(rows), n_columns, figsize=(3.2 * n_columns, 2.1 * len(rows)), squeeze=False,
                             layout="constrained")
    number = 0
    for i, (row_axes, images) in enumerate(zip(axes, rows)):
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        if row_names:
            row_axes[0].set_ylabel(row_names[i], fontweight="bold")
            number = 0
        for ax, image in zip(row_axes, images):
            number += 1
            ax.imshow(image)
            ax.set_title(f"({number})")
    save(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", choices=["curves", "celeba", "widerface", "camera"])
    choice = parser.parse_args().figures
    if choice == "curves":
        curves()
    elif choice == "camera":
        camera_figures()
    else:
        attribute_tests(choice)
