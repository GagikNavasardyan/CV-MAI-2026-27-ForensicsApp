"""U-Net segmentation (Set 11.1): load the U-Net trained in ``notebooks/set11_1_train_unet.ipynb`` and show the
background, the tray and the food of a meal tray image.

The notebook trains on the TrayDataset 3 classes: background (mask classes 0, 2, 3, 4: background, cutlery, form,
straw), tray (mask class 1) and food (mask classes from 5 on), and exports the network to ONNX, which the app runs with
OpenCV's DNN module as the CNN classification tool does, so it needs no PyTorch. ``tray_food_unet_passport.json`` gives
the classes, the input size and the preprocessing. The network gives 3 logits per pixel at 128 × 208; the softmax turns
them into class probabilities, which are resized to the image, and each pixel takes the most probable class.

Opened on a dataset image (``.../XTest/name.jpg``), the tool also reads its mask (``.../yTest/name.png``) and shows the
ground truth and the Dice coefficient of each class.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult
from .cnn_classification import _figure_image, load_passport, passport_lines, passport_path, preprocess


MODEL = Path(__file__).resolve().parents[2] / "models" / "tray_food_unet.onnx"  # models/ is git-ignored
CLASSES = ("background", "tray", "food")  # used when the passport does not say
TRAY = 1  # mask class of 'tray'
FIRST_FOOD = 5  # mask class of 'meatball', the first food class
COLORMAP = "viridis"  # background dark purple, tray teal, food yellow
OVERLAY_ALPHA = 0.45
FIGURE_WIDTH = 15  # inches
MISSING_MODEL = ("Train the model with notebooks/set11_1_train_unet.ipynb; it saves tray_food_unet.onnx and its "
                 "passport in the models folder.")


@dataclass
class UnetModel:
    """The ONNX U-Net and its passport."""

    path: Path
    passport: dict[str, Any]
    net: Any

    @classmethod
    def load(cls, path: Path = MODEL) -> UnetModel:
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
        return list(self.passport.get("classes", CLASSES))

    @property
    def tray_class(self) -> int:
        return int(self.passport.get("dataset", {}).get("tray_class", TRAY))

    @property
    def first_food(self) -> int:
        return int(self.passport.get("dataset", {}).get("food_from_class", FIRST_FOOD))

    def predict(self, image: Image.Image) -> np.ndarray:
        """The class index of every pixel of ``image``, as a (height, width) array."""
        self.net.setInput(preprocess(image, self.passport))
        logits = np.asarray(self.net.forward(), dtype=np.float32)
        if logits.ndim != 4 or logits.shape[1] != len(self.classes):
            raise ValueError(f"{self.path.name} gives output {logits.shape}, not one score per class "
                             f"({len(self.classes)} classes in its passport). {MISSING_MODEL}")
        scores = logits[0] - logits[0].max(axis=0)
        probability = np.exp(scores) / np.exp(scores).sum(axis=0)  # softmax over the classes
        resized = cv2.resize(probability.transpose(1, 2, 0), image.size, interpolation=cv2.INTER_LINEAR)
        return resized.argmax(axis=2).astype(np.uint8)


def mask_path_for(image_path: Path) -> Path | None:
    """Where TrayDataset keeps the mask of an image: ``.../XTest/name.jpg`` → ``.../yTest/name.png``."""
    folder = image_path.parent
    if not folder.name.startswith("X"):
        return None
    return folder.parent / f"y{folder.name[1:]}" / f"{image_path.stem}.png"


def read_ground_truth(path: Path | None, size: tuple[int, int], tray_class: int = TRAY,
                      first_food: int = FIRST_FOOD) -> np.ndarray | None:
    """A TrayDataset mask as the 3 classes (0 background, 1 tray, 2 food), at ``size``; ``None`` without a mask."""
    if path is None or not path.is_file():
        return None
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:  # some masks are saved with 3 identical channels
        mask = mask[..., 0]
    classes = np.zeros(mask.shape, dtype=np.uint8)
    classes[mask == tray_class] = 1
    classes[mask >= first_food] = 2
    return np.asarray(Image.fromarray(classes).resize(size, Image.Resampling.NEAREST))  # NEAREST: no new classes


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    """2 |P ∩ G| / (|P| + |G|) of two boolean masks: 1 when they match, 0 when they do not overlap (1 when both are
    empty)."""
    total = prediction.sum() + truth.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(prediction, truth).sum() / total)


def class_dice(prediction: np.ndarray, truth: np.ndarray, classes: list[str]) -> dict[str, float]:
    """The Dice of each class: its pixels in the prediction against its pixels in the ground truth."""
    return {name: dice(prediction == index, truth == index) for index, name in enumerate(classes)}


def show_segmentation(image: Image.Image, prediction: np.ndarray, classes: list[str],
                      truth: np.ndarray | None = None) -> Image.Image:
    """Original image, segmentation mask and the mask overlaid on the image, as in the slides; with the ground truth
    (and the Dice of each class in the mask's title) when there is one."""
    picture = image.convert("RGB")
    panels = 4 if truth is not None else 3
    height = FIGURE_WIDTH / panels * picture.height / picture.width + 1.2
    figure = Figure(figsize=(FIGURE_WIDTH, height), layout="constrained")
    axes = figure.subplots(1, panels)
    shown = dict(cmap=COLORMAP, vmin=0, vmax=len(classes) - 1, interpolation="nearest")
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
        scores = class_dice(prediction, truth, classes)
        title += "\nDice " + ", ".join(f"{name} {value:.3f}" for name, value in scores.items())
    axes[column].set_title(title)
    axes[column + 1].imshow(picture)
    axes[column + 1].imshow(prediction, alpha=OVERLAY_ALPHA, **shown)
    axes[column + 1].set_title("Overlayed Mask")
    colors = colormaps[COLORMAP](np.linspace(0, 1, len(classes)))  # the colour of each class in the panels
    figure.legend(handles=[Patch(color=color, label=name) for color, name in zip(colors, classes)],
                  loc="outside lower center", ncols=len(classes), frameon=False)
    return _figure_image(figure)


def segmentation_details(model: UnetModel, prediction: np.ndarray,
                         truth: np.ndarray | None) -> dict[str, object]:
    """The result and the passport, for the results panel."""
    details: dict[str, object] = {
        "Operation": "U-Net segmentation (" + ", ".join(model.classes) + ")",
        "Model": str(model.path),
    }
    for index, name in enumerate(model.classes):
        details[f"{name.capitalize()} pixels"] = f"{(prediction == index).mean():.1%}"
    if truth is not None:
        for index, name in enumerate(model.classes):
            details[f"Ground truth {name} pixels"] = f"{(truth == index).mean():.1%}"
        scores = class_dice(prediction, truth, model.classes)
        for name, value in scores.items():
            details[f"Dice {name}"] = f"{value:.3f}"
        details["Mean Dice"] = f"{np.mean(list(scores.values())):.3f}"
    section = ""
    for key, value in passport_lines(model.passport):
        if key.startswith("#"):
            section = key[2:]
        else:
            details[f"{section}: {key}"] = value
    evaluation = model.passport.get("evaluation", {})
    test_dice, test_std = evaluation.get("test_dice"), evaluation.get("test_dice_std", {})
    if isinstance(test_dice, dict):
        for name, value in test_dice.items():
            details[f"Evaluation: Test Dice {name}"] = f"{value:.3f} ± {test_std.get(name, 0):.3f}"
    if evaluation.get("test_mean_dice") is not None:
        details["Evaluation: Test mean Dice"] = f"{evaluation['test_mean_dice']:.3f}"
    return details


class UnetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "U-Net segmentation"
    category = "Deep learning"
    description = "Split a meal tray image into background, tray and food with the U-Net trained on TrayDataset."
    works_on_histogram = False

    def run(self, parent: Any, document: ImageDocument) -> ToolResult | None:
        assert document.original is not None
        # The image as opened: after the first run the current image is the figure.
        image = document.original
        model = UnetModel.load()
        prediction = model.predict(image)
        mask_path = mask_path_for(document.path) if document.path is not None else None
        truth = read_ground_truth(mask_path, image.size, model.tray_class, model.first_food)
        shown = show_segmentation(image, prediction, model.classes, truth)
        food = model.classes.index("food") if "food" in model.classes else len(model.classes) - 1
        message = f"U-Net: {(prediction == food).mean():.1%} of the pixels are food"
        if truth is not None:
            scores = class_dice(prediction, truth, model.classes)
            message += ", Dice " + ", ".join(f"{name} {value:.3f}" for name, value in scores.items())
        else:
            message += " (no mask next to this image, so no ground truth or Dice)"
        return ToolResult(image=shown, message=message + ".", details=segmentation_details(model, prediction, truth))
