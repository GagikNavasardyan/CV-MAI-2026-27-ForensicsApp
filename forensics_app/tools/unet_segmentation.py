"""U-Net segmentation (Set 11.1): load one of the three U-Nets trained on the TrayDataset and show the class of every
pixel of a meal tray image. Each is trained by its own notebook, ``notebooks/set11_1_train_unet_<suffix>.ipynb``:

* ``binary``: food vs. not food, as the course notebook (one logit per pixel, sigmoid and threshold);
* ``3classes``: background, tray and food (the course notebook's multi-class exercise);
* ``43classes``: every class of the dataset, so each food and drink by name.

The notebooks export the networks to ONNX, which the app runs with OpenCV's DNN module as the CNN classification tool
does, so it needs no PyTorch. ``tray_unet_<suffix>_passport.json`` gives the classes (and colours), the input size and
the preprocessing. The multi-class networks give one logit per class and pixel at 128 × 208; the softmax turns them into
class probabilities, which are resized to the image, and each pixel takes the most probable class.

Opened on a dataset image (``.../XTest/name.jpg``), the tool also reads its mask (``.../yTest/name.png``) and shows the
ground truth and the Dice coefficient of each class.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from typing import Any

import cv2
from matplotlib import colormaps
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .cnn_classification import _figure_image, load_passport, passport_lines, passport_path, preprocess
from .dialogs import center_over


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"  # git-ignored
# The three models, each trained by notebooks/set11_1_train_unet_<suffix>.ipynb: (label, suffix).
MODELS = (
    ("Binary: food / not food (as the course notebook)", "binary"),
    ("3 classes: background, tray, food", "3classes"),
    ("43 classes: every food and drink", "43classes"),
)
TRAY = 1  # mask class of 'tray'
FIRST_FOOD = 5  # mask class of 'meatball', the first food class
OVERLAY_ALPHA = 0.45
FIGURE_WIDTH = 17  # inches
MISSING_MODEL = ("Train it with notebooks/set11_1_train_unet_<model>.ipynb; it saves tray_unet_<model>.onnx and its "
                 "passport in the models folder.")


def model_path(suffix: str) -> Path:
    return MODELS_DIR / f"tray_unet_{suffix}.onnx"


@dataclass
class UnetModel:
    """The ONNX U-Net and its passport."""

    path: Path
    passport: dict[str, Any]
    net: Any

    @classmethod
    def load(cls, path: Path) -> UnetModel:
        """``ValueError`` when the model or its passport is missing or unreadable."""
        if not path.is_file():
            raise ValueError(f"No model at {path}. {MISSING_MODEL}")
        passport = load_passport(passport_path(path))
        try:
            net = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as error:
            raise ValueError(f"OpenCV could not read {path.name}: {error}") from error
        return cls(path, passport, net)

    @property
    def classes(self) -> list[str]:
        return [str(name) for name in self.passport["classes"]]

    @property
    def colors(self) -> list[str]:
        """The colour of each class: the passport's, or evenly spread over viridis."""
        colors = self.passport.get("colors")
        if colors and len(colors) == len(self.classes):
            return list(colors)
        return [to_hex(color) for color in colormaps["viridis"](np.linspace(0, 1, len(self.classes)))]

    @property
    def merged(self) -> bool:
        """True for the binary (not food, food) and 3-class (background, tray, food) models, whose last class merges
        all the foods."""
        return self.classes[-1] == "food"

    @property
    def first_food(self) -> int:
        """The first food class of the model (the classes from it on are foods)."""
        if self.merged:
            return len(self.classes) - 1
        return int(self.passport.get("dataset", {}).get("food_from_class", FIRST_FOOD))

    def mask_lookup(self) -> np.ndarray:
        """For every value of a TrayDataset mask (0–255), the model class it counts as."""
        if not self.merged:
            return (np.arange(256) % len(self.classes)).astype(np.uint8)  # one model class per mask class
        dataset = self.passport.get("dataset", {})
        lookup = np.zeros(256, dtype=np.uint8)  # background, and also cutlery, form, straw
        if len(self.classes) == 3:
            lookup[int(dataset.get("tray_class", TRAY))] = 1
        lookup[int(dataset.get("food_from_class", FIRST_FOOD)):] = len(self.classes) - 1
        return lookup

    def predict(self, image: Image.Image) -> np.ndarray:
        """The class index of every pixel of ``image``, as a (height, width) array."""
        self.net.setInput(preprocess(image, self.passport))
        logits = np.asarray(self.net.forward(), dtype=np.float32)
        if logits.ndim == 4 and logits.shape[1] == 1 and len(self.classes) == 2:  # binary: one logit, sigmoid
            probability = cv2.resize(1 / (1 + np.exp(-logits[0, 0])), image.size, interpolation=cv2.INTER_LINEAR)
            threshold = float(self.passport.get("output", {}).get("threshold", 0.5))
            return (probability > threshold).astype(np.uint8)
        if logits.ndim != 4 or logits.shape[1] != len(self.classes):
            raise ValueError(f"{self.path.name} gives output {logits.shape}, not one score per class "
                             f"({len(self.classes)} classes in its passport). {MISSING_MODEL}")
        scores = logits[0] - logits[0].max(axis=0)
        probability = np.exp(scores) / np.exp(scores).sum(axis=0)  # softmax over the classes
        # cv2.resize takes at most 512 channels, far more than the 43 classes.
        resized = cv2.resize(probability.transpose(1, 2, 0), image.size, interpolation=cv2.INTER_LINEAR)
        if resized.ndim == 2:  # a single class
            return np.zeros(resized.shape, dtype=np.uint8)
        return resized.argmax(axis=2).astype(np.uint8)


def mask_path_for(image_path: Path) -> Path | None:
    """Where TrayDataset keeps the mask of an image: ``.../XTest/name.jpg`` → ``.../yTest/name.png``."""
    folder = image_path.parent
    if not folder.name.startswith("X"):
        return None
    return folder.parent / f"y{folder.name[1:]}" / f"{image_path.stem}.png"


def read_ground_truth(path: Path | None, size: tuple[int, int], lookup: np.ndarray) -> np.ndarray | None:
    """A TrayDataset mask as model classes (``lookup[mask value]``), at ``size``; ``None`` without a mask."""
    if path is None or not path.is_file():
        return None
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:  # some masks are saved with 3 identical channels
        mask = mask[..., 0]
    classes = lookup[mask].astype(np.uint8)
    return np.asarray(Image.fromarray(classes).resize(size, Image.Resampling.NEAREST))  # NEAREST: no new classes


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    """2 |P ∩ G| / (|P| + |G|) of two boolean masks: 1 when they match, 0 when they do not overlap (1 when both are
    empty)."""
    total = prediction.sum() + truth.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(prediction, truth).sum() / total)


def class_dice(prediction: np.ndarray, truth: np.ndarray, classes: list[str]) -> dict[str, float]:
    """The Dice of each class in the prediction or the ground truth, largest ground-truth area first."""
    present = np.union1d(np.unique(prediction), np.unique(truth))
    order = sorted(present, key=lambda index: -(truth == index).sum())
    return {classes[index]: dice(prediction == index, truth == index) for index in order}


def mean_dice(scores: dict[str, float]) -> float:
    return float(np.mean(list(scores.values()))) if scores else 1.0


def class_shares(prediction: np.ndarray, classes: list[str], first: int = 0) -> dict[str, float]:
    """The share of the image of each predicted class from ``first`` on, largest first."""
    values, counts = np.unique(prediction, return_counts=True)
    shares = {classes[value]: count / prediction.size for value, count in zip(values, counts) if value >= first}
    return dict(sorted(shares.items(), key=lambda item: -item[1]))


def show_segmentation(image: Image.Image, prediction: np.ndarray, classes: list[str], colors: list[str],
                      truth: np.ndarray | None = None) -> Image.Image:
    """Original image, segmentation mask and the mask overlaid on the image, as in the slides, with a legend of the
    classes shown; with the ground truth (and the mean Dice in the mask's title) when there is one."""
    picture = image.convert("RGB")
    panels = 4 if truth is not None else 3
    height = (FIGURE_WIDTH - 2.5) / panels * picture.height / picture.width + 0.8
    figure = Figure(figsize=(FIGURE_WIDTH, height), layout="constrained")
    axes = figure.subplots(1, panels)
    shown = dict(cmap=ListedColormap(colors), vmin=0, vmax=len(classes) - 1, interpolation="nearest")
    axes[0].imshow(picture)
    axes[0].set_title("Original Image")
    column = 1
    if truth is not None:
        axes[1].imshow(truth, **shown)
        axes[1].set_title("Ground Truth")
        column = 2
    axes[column].imshow(prediction, **shown)
    title = "Segmentation Mask"
    if truth is not None:
        title += f" (mean Dice {mean_dice(class_dice(prediction, truth, classes)):.3f})"
    axes[column].set_title(title)
    axes[column + 1].imshow(picture)
    axes[column + 1].imshow(prediction, alpha=OVERLAY_ALPHA, **shown)
    axes[column + 1].set_title("Overlayed Mask")
    for axis in axes:
        axis.axis("off")
    present = np.unique(prediction) if truth is None else np.union1d(np.unique(prediction), np.unique(truth))
    axes[-1].legend(handles=[Patch(color=colors[index], label=classes[index]) for index in present],
                    loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=False,
                    ncols=1 if len(present) <= 14 else 2)
    return _figure_image(figure)


def segmentation_details(model: UnetModel, prediction: np.ndarray,
                         truth: np.ndarray | None) -> dict[str, object]:
    """The result and the passport, for the results panel."""
    details: dict[str, object] = {
        "Operation": f"U-Net segmentation ({len(model.classes)} classes)",
        "Model": str(model.path),
    }
    for name, share in class_shares(prediction, model.classes).items():
        details[f"Pixels: {name}"] = f"{share:.1%}"
    if truth is not None:
        scores = class_dice(prediction, truth, model.classes)
        details["Mean Dice"] = f"{mean_dice(scores):.3f} over {len(scores)} classes"
        for name, value in scores.items():
            missing = " (not in the ground truth)" if name not in class_shares(truth, model.classes) else ""
            details[f"Dice: {name}"] = f"{value:.3f}{missing}"
    section = ""
    for key, value in passport_lines(model.passport):
        if key.startswith("#"):
            section = key[2:]
        else:
            details[f"{section}: {key}"] = value
    evaluation = model.passport.get("evaluation", {})
    for key, label in (("test_mean_dice", "Test mean Dice"), ("test_food_dice", "Test mean Dice of the foods"),
                       ("test_pixel_accuracy", "Test pixel accuracy")):
        if evaluation.get(key) is not None:
            details[f"Evaluation: {label}"] = f"{evaluation[key]:.3f}"
    for name, value in evaluation.get("test_three_classes", {}).items():
        details[f"Evaluation: Test Dice {name} (merged)"] = f"{value['dice']:.3f} ± {value['std']:.3f}"
    if isinstance(evaluation.get("test_dice"), float):  # binary model: the Dice of the food
        details["Evaluation: Test Dice food"] = f"{evaluation['test_dice']:.3f} ± {evaluation.get('test_dice_std', 0):.3f}"
    if isinstance(evaluation.get("test_dice"), dict):
        for name, value in evaluation["test_dice"].items():
            if value is not None:
                details[f"Evaluation: Test Dice {name}"] = f"{value:.3f}"
    return details


def ask_model(parent: tk.Misc, chosen: str) -> str | None:
    """Let the user pick one of ``MODELS`` (models not trained yet are disabled); its suffix, or ``None`` if cancelled."""
    dialog = tk.Toplevel(parent)
    dialog.withdraw()  # shown once centred, so it never flashes at the default position
    dialog.title("U-Net segmentation")
    dialog.resizable(False, False)
    dialog.transient(parent)
    body = ttk.Frame(dialog, padding=16)
    body.pack()
    ttk.Label(body, text="Model").pack(anchor="w")
    available = [suffix for _, suffix in MODELS if model_path(suffix).is_file()]
    choice = tk.StringVar(dialog, value=chosen if chosen in available else (available or [""])[-1])
    for label, suffix in MODELS:
        trained = suffix in available
        ttk.Radiobutton(body, text=label if trained else f"{label} (not trained yet)", value=suffix,
                        variable=choice, state="normal" if trained else "disabled").pack(anchor="w", pady=2)
    if not available:
        ttk.Label(body, text=f"No model found in {MODELS_DIR}. {MISSING_MODEL}", foreground="#b03030",
                  wraplength=420).pack(anchor="w", pady=(6, 0))
    result: list[str] = []

    def ok(_event: tk.Event | None = None) -> None:
        if choice.get():
            result.append(choice.get())
            dialog.destroy()

    buttons = ttk.Frame(body)
    buttons.pack(fill="x", pady=(16, 0))
    ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
    ttk.Button(buttons, text="Apply", command=ok, default="active",
               state="normal" if available else "disabled").pack(side="right", padx=(0, 6))
    dialog.bind("<Return>", ok)
    dialog.bind("<Escape>", lambda _event: dialog.destroy())
    center_over(dialog, parent.winfo_toplevel())
    dialog.deiconify()
    dialog.grab_set()
    dialog.wait_window()
    return result[0] if result else None


class UnetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "U-Net segmentation"
    category = "Deep learning"
    description = "Segment a meal tray image with a U-Net trained on TrayDataset: binary, 3 classes or every food."
    works_on_histogram = False
    chosen = "43classes"  # the last model used, offered first next time

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.original is not None
        suffix = ask_model(parent, UnetSegmentationTool.chosen)
        if suffix is None:
            return None
        UnetSegmentationTool.chosen = suffix
        # The image as opened: after the first run the current image is the figure.
        image = document.original
        model = UnetModel.load(model_path(suffix))
        prediction = model.predict(image)
        mask_path = mask_path_for(document.path) if document.path is not None else None
        truth = read_ground_truth(mask_path, image.size, model.mask_lookup())
        shown = show_segmentation(image, prediction, model.classes, model.colors, truth)
        foods = class_shares(prediction, model.classes, model.first_food)
        message = "U-Net: " + (", ".join(f"{name} {share:.1%}" for name, share in list(foods.items())[:5])
                               if foods else "no food found")
        if len(foods) > 5:
            message += f" and {len(foods) - 5} more"
        if truth is not None:
            message += f"; mean Dice {mean_dice(class_dice(prediction, truth, model.classes)):.3f}"
        else:
            message += " (no mask next to this image, so no ground truth or Dice)"
        return ToolResult(image=shown, message=message + ".", details=segmentation_details(model, prediction, truth))
