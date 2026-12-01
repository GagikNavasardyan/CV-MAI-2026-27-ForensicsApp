import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage

from forensics_app.core import ImageDocument
from forensics_app.tools.bag_of_words import (
    assign_words,
    build_vocabulary,
    describe,
    load_vocabulary,
    save_vocabulary,
    show_histograms,
    show_vocabulary,
    word_histogram,
)
from forensics_app.tools.bow_classification import (
    CHI2,
    CLASSIFIERS,
    FOREST,
    KERNELS,
    LOGISTIC,
    Prediction,
    RBF,
    SVM,
    chi2_distances,
    classification_result,
    classify,
    describe_parameters,
    intersection_kernel,
    resolved_gamma,
    train_classifier,
    true_class,
)
from forensics_app.tools.clip_zero_shot import prompts, read_classes, show_zero_shot
from forensics_app.tools.cnn_classification import (
    CnnModel,
    classification_details,
    load_passport,
    passport_path,
    passport_text,
    preprocess,
    show_classification as show_cnn_classification,
)
from forensics_app.tools.convolution import (
    _is_integer_prefix,
    _is_kernel_size_prefix,
    _toggle_sign,
    _without_leading_zeros,
    convolve,
    sobel,
)
from forensics_app.tools.corner_detection import VIEWS as CORNER_VIEWS, corner_response, find_corners, show_corners
from forensics_app.tools.dialogs import preview_copy
from forensics_app.tools.feature_projection import (
    Features,
    feature_tensor,
    load_features,
    project,
    read_cifar_binary,
    save_features,
    show_projection,
    stratified_sample,
)
from forensics_app.tools.eigenfaces import build_model, load_faces, load_model, save_model, show_eigenfaces
from forensics_app.tools.face_detection import Face, draw_faces
from forensics_app.tools.edge_detection import VIEWS, detect_edges, show_edges
from forensics_app.tools.grayscale import GrayscaleTool
from forensics_app.tools.histogram import histogram_image
from forensics_app.tools.hog import VIEWS as HOG_VIEWS, extract_hog, show_hog
from forensics_app.tools.keypoints import VIEWS as KEYPOINT_VIEWS, Keypoints, extract_keypoints, show_keypoints
from forensics_app.tools.object_detection import (
    VIEWS as DETECTION_VIEWS,
    detections_from,
    label_path_for,
    read_ground_truth,
    show_detections,
    show_view,
    summary,
)
from forensics_app.tools.person_detection import detect_person, show_detection
from forensics_app.tools.registry import ToolRegistry
from forensics_app.tools.split_channel import SplitChannelTool
from forensics_app.tools.swap_channels import swap_channels
from forensics_app.tools.unet_segmentation import (
    UnetModel,
    class_dice,
    class_shares,
    dice,
    mask_path_for,
    read_ground_truth as read_tray_mask,
    show_segmentation,
)


class FakeTensor(np.ndarray):
    """A NumPy array with torch's ``.cpu()``, enough to stand in for Ultralytics' box tensors."""

    def cpu(self) -> np.ndarray:
        return np.asarray(self)


class FakeYoloResult:
    """What the tools read from an Ultralytics ``Results``: the boxes, the class names and ``plot()`` (BGR)."""

    def __init__(self) -> None:
        self.names = {0: "person", 5: "bus"}
        self.boxes = SimpleNamespace(xyxy=np.array([[10, 20, 50, 90], [0, 0, 100, 60]], float).view(FakeTensor),
                                     conf=np.array([0.62, 0.94]).view(FakeTensor),
                                     cls=np.array([0.0, 5.0]).view(FakeTensor))
        self.speed = {"preprocess": 1.0, "inference": 20.0, "postprocess": 0.5}

    def plot(self) -> np.ndarray:
        pixels = np.zeros((60, 100, 3), np.uint8)
        pixels[..., 0] = 255  # blue in BGR
        return pixels


class ToolTests(unittest.TestCase):
    def test_grayscale_returns_image_without_mutating_document(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (4, 3), "red")
        result = GrayscaleTool().run(None, document)  # parent is unused by this tool
        self.assertEqual(result.image.mode, "L")
        self.assertEqual(document.current.mode, "RGB")

    def test_split_channel_returns_selected_band(self) -> None:
        document = ImageDocument()
        document.current = Image.new("RGB", (2, 2), (10, 20, 30))
        result = SplitChannelTool("G").run(None, document)
        self.assertEqual(result.image.getpixel((0, 0)), 20)

    def test_swap_channels_swaps_two_bands(self) -> None:
        image = Image.new("RGB", (2, 2), (10, 20, 30))
        self.assertEqual(swap_channels(image, "R", "B").getpixel((0, 0)), (30, 20, 10))
        self.assertEqual(swap_channels(image, "G", "R").getpixel((0, 0)), (20, 10, 30))

    def test_histogram_image_is_a_plot(self) -> None:
        plot = histogram_image(Image.new("RGB", (4, 4), (10, 20, 30)))
        self.assertEqual(plot.mode, "RGB")

    def test_channel_button_on_histogram_redraws_that_channel(self) -> None:
        source = Image.new("RGB", (4, 4), (10, 20, 30))
        document = ImageDocument()
        document.current = source
        document.apply(histogram_image(source))
        result = SplitChannelTool("R").run(None, document)
        self.assertIs(result.image.info["histogram_source"], source)

    def test_convolution_flips_the_kernel(self) -> None:
        image = Image.frombytes("L", (3, 1), bytes([10, 20, 30]))
        left_cell = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
        # convolution: out[x] = in[x + 1]; correlation (no flip) would give in[x - 1] = [10, 10, 20]
        self.assertEqual(list(convolve(image, left_cell).getdata()), [20, 30, 30])

    def test_convolution_output_modes_handle_negative_responses(self) -> None:
        step = Image.frombytes("L", (4, 1), bytes([0, 0, 10, 10]))
        horizontal = sobel("Horizontal")
        self.assertEqual(list(convolve(step, horizontal, "Absolute value").getdata()), [0, 40, 40, 0])
        self.assertEqual(list(convolve(step, horizontal, "Clip to 0–255").getdata()), [0, 0, 0, 0])
        self.assertEqual(list(convolve(step, sobel("Vertical")).getdata()), [0, 0, 0, 0])

    def test_convolution_colour_modes_return_one_channel(self) -> None:
        image = Image.new("RGB", (3, 3), (10, 20, 30))
        identity = np.zeros((3, 3))
        identity[1, 1] = 1
        self.assertEqual(convolve(image, identity, channels="Mean of channels").getpixel((1, 1)), 20)
        self.assertEqual(convolve(image, identity, channels="Grayscale").getpixel((1, 1)), 18)  # luminance

    def test_channel_mean_finds_edges_between_equally_bright_colours(self) -> None:
        image = Image.new("RGB", (4, 1), (0, 100, 0))
        image.paste((196, 0, 0), (2, 0, 4, 1))  # same luminance as the green half
        horizontal = sobel("Horizontal")
        self.assertEqual(convolve(image, horizontal, channels="Grayscale").getpixel((1, 0)), 0)
        self.assertEqual(convolve(image, horizontal, channels="Mean of channels").getpixel((1, 0)), 170)

    def test_normalized_ones_kernel_is_a_mean_blur(self) -> None:
        image = Image.frombytes("L", (5, 1), bytes([0, 0, 90, 0, 0]))
        ones = np.ones((3, 3))
        self.assertEqual(list(convolve(image, ones, normalize=True).getdata()), [0, 30, 30, 30, 0])
        self.assertEqual(list(convolve(image, ones).getdata()), [0, 255, 255, 255, 0])  # sum of 3 rows of 90
        flat = Image.new("RGB", (4, 4), (40, 80, 120))
        self.assertEqual(convolve(flat, np.ones((7, 7)), normalize=True).getpixel((2, 2)), 80)

    def test_normalize_scales_zero_sum_kernels_by_their_positive_weights(self) -> None:
        step = Image.frombytes("L", (4, 1), bytes([0, 0, 10, 10]))
        self.assertEqual(list(convolve(step, sobel("Horizontal"), normalize=True).getdata()), [0, 10, 10, 0])  # 40 / 4
        edge = np.zeros((40, 40), dtype=np.uint8)
        edge[:, 20:] = 255
        for size in (3, 7, 15):  # a full black-to-white edge peaks at exactly 255, whatever the size
            result = np.asarray(convolve(Image.fromarray(edge), sobel("Horizontal", size), normalize=True))
            self.assertEqual(int(result.max()), 255, size)
            self.assertEqual(int(result[:, 0].max()), 0, size)  # flat areas stay black
        self.assertEqual(list(convolve(step, np.zeros((3, 3)), normalize=True).getdata()), [0, 0, 0, 0])

    def test_slide_box_blurs_with_rectangular_kernels(self) -> None:
        # Set 3.1: np.ones((1, 15)) / 15, its transpose, and np.ones((15, 15)) / 225
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 256, (40, 50)).astype(np.uint8)
        image = Image.fromarray(pixels)
        for shape in ((1, 15), (15, 1), (15, 15)):
            expected = ndimage.convolve(pixels.astype(np.float64), np.ones(shape) / np.prod(shape), mode="nearest")
            result = np.asarray(convolve(image, np.ones(shape), normalize=True))
            self.assertTrue(np.array_equal(result, np.rint(expected).astype(np.uint8)), shape)

    def test_even_sized_kernels(self) -> None:
        rng = np.random.default_rng(1)
        pixels = rng.integers(0, 256, (20, 30)).astype(np.uint8)
        for shape in ((2, 2), (1, 4), (6, 3)):
            expected = ndimage.convolve(pixels.astype(np.float64), np.ones(shape) / np.prod(shape), mode="nearest")
            result = np.asarray(convolve(Image.fromarray(pixels), np.ones(shape), normalize=True))
            self.assertTrue(np.array_equal(result, np.rint(expected).astype(np.uint8)), shape)

    def test_sobel_kernels_match_opencv(self) -> None:
        self.assertEqual(sobel("Horizontal", 3).tolist(), [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        self.assertEqual(sobel("Vertical", 3).tolist(), [[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        self.assertEqual(sobel("Horizontal", 5)[2].tolist(), [-6, -12, 0, 12, 6])
        self.assertEqual(sobel("Horizontal", 7)[0].tolist(), [-1, -4, -5, 0, 5, 4, 1])
        self.assertTrue(np.array_equal(sobel("Vertical", 5), sobel("Horizontal", 5).T))

    def test_convolution_accepts_larger_kernels(self) -> None:
        image = Image.frombytes("L", (5, 1), bytes([10, 20, 30, 40, 50]))
        two_left = np.zeros((5, 5))
        two_left[2, 0] = 1  # convolution: out[x] = in[x + 2]
        self.assertEqual(list(convolve(image, two_left).getdata()), [30, 40, 50, 50, 50])

    def test_kernel_cells_accept_only_integers(self) -> None:
        for text in ("", "-", "0", "7", "-12", "100"):
            self.assertTrue(_is_integer_prefix(text), text)
        for text in ("a", "1a", "0.5", "1.", "--1", "1-", "+1", " 1", "1e3"):
            self.assertFalse(_is_integer_prefix(text), text)

    def test_kernel_size_boxes_accept_only_1_to_15(self) -> None:
        for text in ("", "1", "2", "9", "10", "15"):
            self.assertTrue(_is_kernel_size_prefix(text), text)
        for text in ("0", "01", "16", "99", "100", "-1", "a", "1.5", " 3"):
            self.assertFalse(_is_kernel_size_prefix(text), text)

    def test_kernel_cells_drop_leading_zeros(self) -> None:
        cases = {"00": "0", "01": "1", "007": "7", "-05": "-5", "-0": "-", "0": "0", "100": "100", "-": "-", "": ""}
        for text, expected in cases.items():
            self.assertEqual(_without_leading_zeros(text), expected, text)

    def test_minus_key_toggles_the_sign(self) -> None:
        cases = {"3": "-3", "-3": "3", "12": "-12", "0": "-", "": "-", "-": ""}
        for text, expected in cases.items():
            self.assertEqual(_toggle_sign(text), expected, text)

    def test_canny_finds_the_border_of_a_square(self) -> None:
        image = Image.new("L", (40, 40), 0)
        image.paste(255, (10, 10, 30, 30))
        edges = detect_edges(image)
        self.assertTrue(edges[20, 9:12].any())  # left side of the square
        self.assertFalse(edges[20, 15:25].any())  # flat inside
        self.assertGreater(detect_edges(image, sigma=0.5).sum(), 0)
        with self.assertRaises(ValueError):
            detect_edges(image, low=0.3, high=0.2)

    def test_edge_views(self) -> None:
        image = Image.new("RGB", (4, 1), (100, 100, 100))
        edges = np.array([[False, True, False, False]])
        self.assertEqual(show_edges(image, edges).mode, "L")
        self.assertEqual(list(show_edges(image, edges).getdata()), [0, 255, 0, 0])
        red = show_edges(image, edges, "Coloured edges")
        self.assertEqual(red.getpixel((1, 0)), (255, 0, 0))
        self.assertEqual(red.getpixel((0, 0)), (100, 100, 100))
        overlay = show_edges(image, edges, "Transparent overlay")
        self.assertEqual(overlay.getpixel((1, 0)), (178, 50, 50))
        self.assertEqual(overlay.getpixel((0, 0)), (50, 50, 50))
        dim = show_edges(image, edges, "Bright edges, dim image")
        self.assertEqual(dim.getpixel((1, 0)), (255, 255, 255))
        self.assertEqual(dim.getpixel((0, 0)), (40, 40, 40))
        for view in VIEWS[1:]:
            self.assertEqual(show_edges(image, edges, view).size, image.size, view)
        self.assertEqual(show_edges(image, edges, "Coloured edges", colour="Blue").getpixel((1, 0)), (0, 0, 255))
        self.assertEqual(show_edges(image, edges, "Transparent overlay", colour="Green", opacity=1).getpixel((1, 0)),
                         (0, 255, 0))
        self.assertEqual(show_edges(image, edges, "Bright edges, dim image", brightness=0).getpixel((0, 0)), (0, 0, 0))
        square = np.zeros((9, 9), dtype=bool)
        square[4, 2:7] = True
        contour = show_edges(Image.new("L", (9, 9), 100), square, "Contour overlay")
        self.assertEqual(contour.getpixel((4, 3)), (255, 0, 0))  # outline just above the edge line
        self.assertEqual(contour.getpixel((0, 0)), (100, 100, 100))

    def test_edges_are_drawn_on_the_colour_image_by_default(self) -> None:
        image = Image.new("RGB", (3, 1), (200, 100, 0))
        edges = np.array([[False, True, False]])
        self.assertEqual(show_edges(image, edges, "Coloured edges", colour="Blue").getpixel((0, 0)), (200, 100, 0))
        self.assertEqual(show_edges(image, edges, "Coloured edges", colour="Blue").getpixel((1, 0)), (0, 0, 255))
        gray = show_edges(image, edges, "Coloured edges", base="Grayscale").getpixel((0, 0))
        self.assertEqual(gray, (118, 118, 118))  # luminance of the orange: 0.299 × 200 + 0.587 × 100
        self.assertEqual(show_edges(image, edges, "Bright edges, dim image").getpixel((0, 0)), (80, 40, 0))

    def test_edge_thickness_widens_edges_but_not_the_edge_map(self) -> None:
        image = Image.new("L", (9, 9), 100)
        edges = np.zeros((9, 9), dtype=bool)
        edges[4, 4] = True
        thick = np.asarray(show_edges(image, edges, "Coloured edges", colour="Green", thickness=3))
        self.assertEqual(int((thick == (0, 255, 0)).all(axis=2).sum()), 9)  # a 3 × 3 block
        self.assertEqual(int(np.asarray(show_edges(image, edges, thickness=3)).astype(bool).sum()), 1)
        wide = np.asarray(show_edges(image, edges, "Contour overlay", thickness=1)).copy()
        wider = np.asarray(show_edges(image, edges, "Contour overlay", thickness=4))
        self.assertGreater(int((wider == (255, 0, 0)).all(axis=2).sum()), int((wide == (255, 0, 0)).all(axis=2).sum()))

    def test_hog_descriptor_length_follows_cells_and_blocks(self) -> None:
        image = Image.new("RGB", (48, 64), (100, 100, 100))
        image.paste((255, 255, 255), (16, 16, 32, 48))
        descriptor, hog_image = extract_hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        self.assertEqual(descriptor.size, (8 - 1) * (6 - 1) * 2 * 2 * 9)  # blocks down × across × cells × bins
        self.assertEqual(hog_image.shape, (64, 48))
        self.assertGreater(hog_image.max(), 0)
        gray, _ = extract_hog(image, 4, (8, 8), (2, 2), gradients="Grayscale")
        self.assertEqual(gray.size, 7 * 5 * 2 * 2 * 4)
        tall, _ = extract_hog(image, 9, (16, 8), (1, 3))  # 4 × 6 cells of 16 × 8 px, blocks 1 cell high, 3 wide
        self.assertEqual(tall.size, (4 - 0) * (6 - 2) * 1 * 3 * 9)
        with self.assertRaises(ValueError):
            extract_hog(image, 9, (16, 16), (4, 4))  # a 64 px block in a 48 px wide image
        with self.assertRaises(ValueError):
            extract_hog(image, 9, (8, 16), (2, 4))  # 64 px wide again, though only 16 px high

    def test_hog_views(self) -> None:
        image = Image.new("RGB", (2, 1), (100, 100, 100))
        hog_image = np.array([[0.0, 0.5]])
        self.assertEqual(list(show_hog(image, hog_image).getdata()), [0, 255])
        self.assertEqual(list(show_hog(image, np.zeros((1, 2))).getdata()), [0, 0])
        over = show_hog(image, hog_image, "Over the image", brightness=0.5)
        self.assertEqual(over.getpixel((0, 0)), (50, 50, 50))
        self.assertEqual(over.getpixel((1, 0)), (255, 217, 0))
        self.assertEqual(show_hog(image, hog_image, "Side by side").size, (4, 1))
        for view in HOG_VIEWS:
            self.assertEqual(show_hog(image, hog_image, view).height, 1, view)

    def test_draw_faces_marks_box_and_landmarks(self) -> None:
        image = Image.new("L", (100, 100), 128)
        face = Face((20, 30, 40, 50), ((30.0, 45.0), (50.0, 45.0), (40.0, 55.0), (32.0, 65.0), (48.0, 65.0)), 0.9)
        result = draw_faces(image, [face])
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((20, 55)), (0, 255, 0))  # left edge of the box
        self.assertEqual(result.getpixel((40, 55)), (0, 0, 255))  # the nose
        self.assertEqual(draw_faces(image, [face], landmarks=False).getpixel((40, 55)), (128, 128, 128))
        self.assertEqual(image.mode, "L")  # the input is untouched

    def test_eigenfaces_build_save_and_load(self) -> None:
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for person in ("Ada_Lovelace", "Alan_Turing"):
                (root / "train" / person).mkdir(parents=True)
                for index in range(4):
                    Image.fromarray(rng.integers(0, 256, (10, 8), dtype=np.uint8)).save(
                        root / "train" / person / f"{index}.png")
            faces = load_faces(root)
            self.assertEqual(faces.images.shape, (8, 10, 8))
            self.assertEqual(faces.names[0], "Ada Lovelace")
            self.assertEqual(faces.paths[0], "train/Ada_Lovelace/0.png")
            model = build_model(faces, 7)  # 8 centred faces span at most 7 directions
            u = model.eigenfaces.reshape(7, -1)
            np.testing.assert_allclose(u @ u.T, np.eye(7), atol=1e-10)  # orthonormal
            np.testing.assert_allclose(model.project(faces.images), model.coefficients)
            np.testing.assert_allclose(model.mean + np.tensordot(model.coefficients[0], model.eigenfaces, 1),
                                       faces.images[0], atol=1e-8)  # all components rebuild the face exactly
            self.assertAlmostEqual(model.explained_variance_ratio.sum(), 1.0)
            with self.assertRaises(ValueError):
                build_model(faces, 8)
            save_model(model, root)
            loaded = load_model(root)
            np.testing.assert_allclose(loaded.coefficients, model.coefficients)
            self.assertEqual((loaded.names, loaded.paths), (model.names, model.paths))
            self.assertEqual(show_eigenfaces(model, 6).mode, "RGB")
        with self.assertRaises(ValueError):
            load_faces(Path(folder))  # gone, so there are no faces

    def test_visual_words_are_the_closest_centres(self) -> None:
        centroids = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        descriptors = np.array([[1.0, 1.0], [9.0, 2.0], [2.0, 9.0], [8.0, 0.0]])
        np.testing.assert_array_equal(assign_words(descriptors, centroids), [0, 1, 2, 1])
        self.assertEqual(len(assign_words(np.empty((0, 2)), centroids)), 0)
        np.testing.assert_allclose(word_histogram(np.array([0, 1, 1, 1]), 3), [0.25, 0.75, 0])
        np.testing.assert_array_equal(word_histogram(np.empty(0, dtype=int), 3), [0, 0, 0])  # no keypoints

    def test_histogram_kernels(self) -> None:
        histograms = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.5, 0.0]])
        distances = chi2_distances(histograms, histograms)
        np.testing.assert_allclose(np.diag(distances), 0)
        self.assertAlmostEqual(distances[0, 1], 0.25 / 0.5 + 0 + 0.25 / 0.5)  # empty bins in both count 0
        np.testing.assert_allclose(distances, distances.T)
        np.testing.assert_allclose(intersection_kernel(histograms, histograms)[0], [1.0, 0.5, 1.0])
        self.assertAlmostEqual(resolved_gamma(CHI2, 0.0, histograms), 1 / distances.mean())  # auto
        self.assertEqual(resolved_gamma(CHI2, 2.5, histograms), 2.5)
        self.assertEqual(resolved_gamma(RBF, 0.0), "scale")

    def test_bag_of_words_build_save_load_and_classify(self) -> None:
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label in ("blocks", "stripes"):
                (root / label).mkdir()
                for index in range(8):
                    pixels = np.full((96, 96), 40, dtype=np.uint8)
                    if label == "blocks":  # bright squares: ORB corners
                        for row, col in rng.integers(8, 72, (6, 2)):
                            pixels[row:row + 16, col:col + 16] = 220
                    else:  # thin bars, ending inside the image so they have corners
                        for row, col in rng.integers(8, 56, (5, 2)):
                            pixels[row:row + 32, col:col + rng.integers(2, 6)] = 220
                    Image.fromarray(pixels).save(root / label / f"{index}.png")
            parameters = {"n_keypoints": 50, "fast_threshold": 0.05}
            vocabulary, examples = build_vocabulary(root, "ORB", parameters, 4)
            self.assertEqual(vocabulary.classes, ["blocks", "stripes"])
            self.assertEqual((len(vocabulary.train), len(vocabulary.test)), (12, 4))  # 75/25 per class
            self.assertFalse({path for path, _ in vocabulary.train} & {path for path, _ in vocabulary.test})
            self.assertEqual(vocabulary.centroids.shape, (4, 256))
            self.assertEqual(vocabulary.histograms.shape, (12, 4))
            np.testing.assert_allclose(vocabulary.histograms.sum(axis=1), 1)
            save_vocabulary(vocabulary, root)
            loaded = load_vocabulary(root)
            np.testing.assert_array_equal(loaded.centroids, vocabulary.centroids)
            np.testing.assert_array_equal(loaded.histograms, vocabulary.histograms)
            self.assertEqual((loaded.train, loaded.test), (vocabulary.train, vocabulary.test))
            self.assertEqual(show_vocabulary(loaded, examples).mode, "RGB")

            path, label = loaded.test[0]
            with Image.open(root / path) as image_file:
                image = image_file.convert("RGB")
            row = describe(image, loaded)
            self.assertEqual(show_histograms([row], loaded).mode, "RGB")
            self.assertEqual(true_class(root / path, root, loaded), ("test", label))
            self.assertIsNone(true_class(None, root, loaded))
            settings = [(name, {}) for name in CLASSIFIERS] + [(SVM, {"kernel": kernel, "C": 10.0, "gamma": 0.0})
                                                               for kernel in KERNELS]
            settings += [(SVM, {"kernel": RBF, "C": 1.0, "gamma": 5.0}), (LOGISTIC, {"C": 0.1}),
                         (FOREST, {"n_estimators": 20, "max_depth": 3})]
            for name, parameters in settings:
                prediction = classify(row.histogram, train_classifier(loaded, name, parameters))
                self.assertIn(prediction.label, loaded.classes)
                self.assertAlmostEqual(prediction.probabilities.sum(), 1.0)
                self.assertEqual(prediction.probability, prediction.ranked()[0][1])
            self.assertIn("(auto)", describe_parameters(SVM, {}, loaded))  # χ² with gamma left on auto
            self.assertEqual(describe_parameters(FOREST, {"n_estimators": 20, "max_depth": 0}, loaded),
                             "20 trees, max depth none")
            classifier = train_classifier(loaded)
            panel, summary, details = classification_result(image, row, loaded, classifier, ("test", label))
            self.assertTrue(summary.startswith(f"p({details['Predicted']}) = "))
            self.assertEqual(panel.mode, "RGB")
            histogram_only, _, details = classification_result(image, row, loaded, None)
            self.assertNotIn("Predicted", details)  # not classified until asked
            with self.assertRaises(ValueError):  # a flat image has no keypoints, so no visual words
                classify(describe(Image.new("L", (64, 64), 128), loaded).histogram, classifier)
            with self.assertRaises(ValueError):
                load_vocabulary(root / "blocks")  # no vocabulary saved there

    def test_person_detection_finds_the_template_in_a_flat_scene(self) -> None:
        template = Image.new("RGB", (16, 32), (60, 60, 60))
        template.paste((230, 230, 230), (4, 4, 12, 28))
        scene = Image.new("RGB", (64, 48), (120, 120, 120))
        scene.paste(template, (37, 11))  # x, y: the last possible column, so the scan must reach it
        detection = detect_person(scene, template, orientations=9, step=1)
        self.assertEqual(detection.best_euclidean, (11, 37))  # (row, column)
        self.assertEqual(detection.best_dot, (11, 37))
        self.assertEqual(detection.windows, (48 - 32 + 1) * (64 - 16 + 1))
        self.assertAlmostEqual(detection.euclidean.min(), 0.0)
        coarse = detect_person(scene, template, orientations=9, step=4)
        self.assertEqual((coarse.rows.size, coarse.cols.size), (5, 13))
        with self.assertRaises(ValueError):
            detect_person(template, scene)  # the template is larger than the image
        with self.assertRaises(ValueError):
            detect_person(scene, template, step=0)

    def test_person_detection_views(self) -> None:
        template = Image.new("RGB", (16, 32), (60, 60, 60))
        template.paste((230, 230, 230), (4, 4, 12, 28))
        scene = Image.new("RGB", (40, 40), (120, 120, 120))
        scene.paste(template, (10, 5))
        detection = detect_person(scene, template, orientations=9, step=1)
        boxed = show_detection(scene, detection, "Euclidean distance")
        self.assertEqual(boxed.size, scene.size)
        self.assertEqual(boxed.getpixel((10, 5)), (255, 0, 0))  # top-left corner of the box
        self.assertEqual(boxed.getpixel((25, 36)), (255, 0, 0))  # bottom-right corner
        self.assertEqual(boxed.getpixel((0, 0)), (120, 120, 120))
        self.assertEqual(show_detection(scene, detection, "Dot product").getpixel((10, 5)), (255, 0, 0))
        side = show_detection(scene, detection)
        title_height = side.height - 40
        self.assertGreater(title_height, 0)  # titles below the panels
        self.assertEqual(side.width, 3 * 40 + 2 * 8)
        self.assertEqual(side.getpixel((10, 5)), (60, 60, 60))  # the first panel has no box
        self.assertEqual(side.getpixel((48 + 10, 5)), (255, 0, 0))  # the second one has
        self.assertTrue((np.asarray(side)[40:] < 128).any())  # some dark title text

    def test_corner_detection_finds_the_corners_of_a_square(self) -> None:
        image = Image.new("L", (40, 40), 0)
        image.paste(255, (10, 10, 30, 30))  # corners at rows/columns 10 and 29
        expected = {(10, 10), (10, 29), (29, 10), (29, 29)}
        # a right angle leaves only 11 of FAST's 16 circle pixels darker in a row, so n=12 misses it
        self.assertEqual(len(find_corners(corner_response(image, "FAST", n=12))), 0)
        for detector, parameters in (("FAST", {"n": 9}), ("Harris", {})):
            corners = find_corners(corner_response(image, detector, **parameters), min_distance=5)
            found = {tuple(int(v) for v in corner) for corner in corners}
            self.assertEqual(len(found), 4, detector)
            for corner in expected:  # each detected within a pixel or two
                self.assertTrue(any(abs(corner[0] - r) <= 2 and abs(corner[1] - c) <= 2 for r, c in found), detector)
        self.assertEqual(len(find_corners(corner_response(Image.new("L", (20, 20), 90), "Harris"))), 0)
        with self.assertRaises(ValueError):
            corner_response(image, "Unknown")

    def test_corner_peak_threshold_drops_weak_corners(self) -> None:
        response = np.zeros((30, 30))
        response[5, 5], response[20, 20] = 1.0, 0.2
        self.assertEqual(len(find_corners(response, threshold_rel=0.1)), 2)
        self.assertEqual(find_corners(response, threshold_rel=0.5).tolist(), [[5, 5]])
        response[7, 7] = 0.9  # within min_distance of the strongest peak
        self.assertEqual(len(find_corners(response, threshold_rel=0.1, min_distance=1)), 3)
        self.assertEqual(len(find_corners(response, threshold_rel=0.1, min_distance=3)), 2)

    def test_corner_views(self) -> None:
        image = Image.new("L", (20, 10), 100)
        response = np.zeros((10, 20))
        response[5, 10] = 1.0
        corners = np.array([[5, 10]])
        marked = show_corners(image, response, corners, radius=3)
        self.assertEqual(marked.getpixel((13, 5)), (255, 0, 0))  # right edge of the circle
        self.assertEqual(marked.getpixel((10, 5)), (100, 100, 100))  # its centre stays visible
        self.assertEqual(show_corners(image, response, corners, "Side by side").size, (40, 10))
        response_map = show_corners(image, response, corners, "Response map")
        self.assertNotEqual(response_map.getpixel((10, 5)), response_map.getpixel((0, 0)))
        for view in CORNER_VIEWS:
            self.assertEqual(show_corners(image, response, corners, view).height, 10, view)

    def test_keypoint_extractors_return_descriptors(self) -> None:
        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 256, (96, 128)).astype(np.uint8))
        orb = extract_keypoints(image, "ORB", n_keypoints=30)
        self.assertEqual(len(orb), 30)
        self.assertEqual(orb.descriptors.shape, (30, 256))  # 256 binary tests per keypoint
        self.assertEqual(orb.descriptors.dtype, bool)
        sift = extract_keypoints(image, "SIFT", n_octaves=3)
        self.assertGreater(len(sift), 0)
        self.assertEqual(sift.descriptors.shape, (len(sift), 128))  # 4 × 4 cells × 8 orientations
        for keypoints in (orb, sift):
            self.assertEqual(keypoints.sizes.shape, (len(keypoints),))
            self.assertTrue(((keypoints.points >= 0) & (keypoints.points < (96, 128))).all())
        flat = extract_keypoints(Image.new("L", (40, 40), 90), "SIFT")  # skimage raises; we return nothing
        self.assertEqual((len(flat), flat.descriptors.shape), (0, (0, 128)))
        with self.assertRaises(ValueError):
            extract_keypoints(image, "Unknown")

    def test_keypoint_orientations_point_along_the_image_axes(self) -> None:
        square = np.zeros((100, 100), dtype=np.uint8)
        square[40:80, 40:80] = 255
        sift = extract_keypoints(Image.fromarray(square), "SIFT")
        near = np.hypot(*(sift.points - (47, 47)).T) < 3  # the top-left corner
        angles = np.degrees(sift.orientations[near]) % 360
        self.assertGreater(len(angles), 0)
        self.assertTrue(((angles >= 0) & (angles <= 90)).all(), angles)  # gradients point right (+x) and down (+y)

    def test_keypoint_views(self) -> None:
        image = Image.new("L", (40, 30), 100)
        keypoints = Keypoints("ORB", np.array([[15.0, 20.0]]), np.array([8.0]), np.array([0.0]), np.zeros((1, 256)))
        fixed = show_keypoints(image, keypoints, radius=3)
        self.assertEqual(fixed.getpixel((23, 15)), (255, 0, 0))  # right edge of the circle
        self.assertEqual(fixed.getpixel((28, 15)), (100, 100, 100))
        rich = show_keypoints(image, keypoints, "Size and orientation")
        self.assertEqual(rich.getpixel((28, 15)), (255, 0, 0))  # the circle has the keypoint's size
        self.assertEqual(rich.getpixel((24, 15)), (255, 0, 0))  # the orientation line points along +x
        self.assertEqual(rich.getpixel((16, 15)), (100, 100, 100))  # and not the other way
        for view in KEYPOINT_VIEWS:
            self.assertEqual(show_keypoints(image, keypoints, view).size, image.size, view)

    def test_sift_sigma_must_survive_the_upsampling(self) -> None:
        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 256, (64, 64)).astype(np.uint8))
        for upsampling, too_small, smallest in ((4, 1.6, 2.0), (2, 0.99, 1.0), (1, 0.49, 0.5)):
            with self.assertRaisesRegex(ValueError, f"at least {smallest:g}"):
                extract_keypoints(image, "SIFT", upsampling=upsampling, sigma_min=too_small, n_octaves=2)
            extract_keypoints(image, "SIFT", upsampling=upsampling, sigma_min=smallest, n_octaves=2)  # no error

    def test_large_images_preview_on_a_smaller_copy(self) -> None:
        small = Image.new("L", (800, 600))
        self.assertEqual(preview_copy(small, 1200), (small, 1.0))
        copy, factor = preview_copy(Image.new("L", (3000, 2000)), 1200)
        self.assertEqual(copy.size, (1200, 800))
        self.assertAlmostEqual(factor, 2.5)
        keypoints = Keypoints("SIFT", np.array([[10.0, 20.0]]), np.array([3.0]), np.array([1.0]), np.ones((1, 128)))
        full = keypoints.scaled(factor)
        self.assertEqual(full.points.tolist(), [[25.0, 50.0]])
        self.assertEqual((full.sizes.tolist(), full.orientations.tolist()), ([7.5], [1.0]))

    def test_cnn_preprocessing_follows_the_passport(self) -> None:
        image = Image.new("RGB", (64, 48), (255, 0, 51))
        passport = {"classes": ["a"], "preprocessing": {"input_size": [8, 16], "scale": 1 / 255}}
        batch = preprocess(image, passport)
        self.assertEqual(batch.shape, (1, 8, 16, 3))  # NHWC, as Keras exports
        np.testing.assert_allclose(batch[0, 0, 0], [1.0, 0.0, 0.2], atol=1e-6)
        passport["preprocessing"].update(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], layout="NCHW")
        batch = preprocess(image, passport)
        self.assertEqual(batch.shape, (1, 3, 8, 16))
        np.testing.assert_allclose(batch[0, :, 0, 0], [1.0, -1.0, -0.6], atol=1e-6)  # InceptionV3's [-1, 1]

    def test_cnn_model_loads_with_its_passport_and_classifies(self) -> None:
        # tests/data/tiny_cnn.onnx: conv 3x3 -> ReLU -> max pool -> dense -> softmax on 8x8 NHWC input, 3 classes
        history = {"loss": [1.0, 0.5], "accuracy": [0.5, 0.8], "val_loss": [1.1, 0.7], "val_accuracy": [0.4, 0.7]}
        passport = {
            "name": "Tiny CNN",
            "dataset": {"name": "Toy", "train": 10, "validation": 2, "test": 3},
            "classes": ["cat", "dog", "ship"],
            "preprocessing": {"input_size": [8, 8], "scale": 1 / 255, "steps": ["Resize to 8 x 8", "Divide by 255"]},
            "training": {"optimizer": "Adam", "epochs": 2, "history": history},
            "evaluation": {"test_accuracy": 0.7, "test_loss": 0.8},
        }
        with tempfile.TemporaryDirectory() as folder:
            model_file = Path(folder) / "tiny_cnn.onnx"
            shutil.copyfile(Path(__file__).parent / "data" / "tiny_cnn.onnx", model_file)
            with self.assertRaisesRegex(ValueError, "No passport"):
                CnnModel.load(model_file)
            passport_path(model_file).write_text(json.dumps({"classes": []}))
            with self.assertRaisesRegex(ValueError, "not a model passport"):
                load_passport(passport_path(model_file))
            passport_path(model_file).write_text(json.dumps(passport))
            model = CnnModel.load(model_file)
            rng = np.random.default_rng(0)
            image = Image.fromarray(rng.integers(0, 256, (40, 30, 3)).astype(np.uint8))
            prediction = model.predict(image)
            self.assertIn(prediction.label, passport["classes"])
            self.assertAlmostEqual(prediction.probabilities.sum(), 1.0, places=5)
            self.assertEqual(show_cnn_classification(image, prediction, model.passport).mode, "RGB")
            text = passport_text(model.passport)
            for expected in ("DATASET", "Training images: 10", "cat, dog, ship", "Step 1: Resize to 8 x 8",
                             "Final validation accuracy: 0.700", "Test accuracy: 0.700"):
                self.assertIn(expected, text)
            details = classification_details(model, prediction)
            self.assertEqual(details["Predicted"], prediction.label)
            self.assertEqual(details["Dataset: Name"], "Toy")
            passport["classes"] = ["cat", "dog"]
            passport_path(model_file).write_text(json.dumps(passport))
            with self.assertRaisesRegex(ValueError, "3 scores"):
                CnnModel.load(model_file).predict(image)
            with self.assertRaisesRegex(ValueError, "No model"):
                CnnModel.load(Path(folder) / "missing.onnx")

    def test_cifar_binary_test_batch_is_read_as_rgb_images(self) -> None:
        import io
        import tarfile

        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[0, 0] = (10, 20, 30)
        records = b"".join(bytes([label]) + image.transpose(2, 0, 1).tobytes() for label in (3, 7))
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "cifar.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in (("test_batch.bin", records), ("batches.meta.txt", b"cat\ndog\n\n")):
                    info = tarfile.TarInfo(f"cifar-10-batches-bin/{name}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            test = read_cifar_binary(archive)
        self.assertEqual(test.images.shape, (2, 32, 32, 3))
        self.assertEqual(test.images[1, 0, 0].tolist(), [10, 20, 30])
        self.assertEqual(test.labels.tolist(), [3, 7])
        self.assertEqual(test.classes, ["cat", "dog"])

    def test_feature_projection_samples_projects_and_draws(self) -> None:
        rng = np.random.default_rng(0)
        labels = np.repeat(np.arange(3), 40)
        vectors = (rng.normal(size=(120, 16)) + labels[:, None] * 6).astype(np.float32)
        features = Features(vectors, labels, labels[::-1].copy(), ["a", "b", "c"], "toy.onnx", "toy/Relu:0")
        self.assertAlmostEqual(features.accuracy, 40 / 120)
        sample = stratified_sample(labels, 30)
        self.assertEqual(np.bincount(labels[sample]).tolist(), [10, 10, 10])
        self.assertEqual(len(stratified_sample(labels, 500)), 120)
        with tempfile.TemporaryDirectory() as folder:
            loaded = load_features(save_features(features, Path(folder) / "toy.npz"))
        np.testing.assert_array_equal(loaded.features, vectors)
        self.assertEqual((loaded.classes, loaded.model, loaded.tensor), (features.classes, "toy.onnx", "toy/Relu:0"))
        projection = project(features, 60, perplexity=10, neighbours=8)
        self.assertEqual((projection.tsne.shape, projection.umap.shape), ((60, 2), (60, 2)))
        for colour_by in ("True class", "Predicted class"):
            self.assertEqual(show_projection(features, projection, colour_by).mode, "RGB")
        with self.assertRaisesRegex(ValueError, "perplexity"):
            project(features, 20, perplexity=30, neighbours=8)

    def test_feature_tensor_needs_a_keras_relu_layer(self) -> None:
        import cv2

        net = cv2.dnn.readNetFromONNX(str(Path(__file__).parent / "data" / "tiny_cnn.onnx"))
        with self.assertRaisesRegex(ValueError, "no ReLU layer"):
            feature_tensor(net)

    def test_yolo_detections_are_read_from_the_result_most_confident_first(self) -> None:
        detections = detections_from(FakeYoloResult())
        self.assertEqual([(d.label, d.class_id) for d in detections], [("bus", 5), ("person", 0)])
        self.assertEqual(detections[0].box, (0.0, 0.0, 100.0, 60.0))
        self.assertAlmostEqual(detections[1].confidence, 0.62)
        self.assertEqual(summary(detections), "1 × bus, 1 × person")
        self.assertEqual(summary([]), "nothing")

    def test_yolo_views(self) -> None:
        image = Image.new("L", (100, 60), 200)
        result = FakeYoloResult()
        detections = detections_from(result)
        drawn = show_detections(image, detections)
        self.assertEqual(drawn.mode, "RGB")
        self.assertGreater(drawn.width, drawn.height)  # keeps the image's landscape shape
        self.assertEqual(show_view(image, result, detections, DETECTION_VIEWS[1]).getpixel((0, 0)), (0, 0, 255))
        # Not converted, plot()'s BGR blue reads as red: the "why are the people blue?" swap.
        self.assertEqual(show_view(image, result, detections, DETECTION_VIEWS[2]).getpixel((0, 0)), (255, 0, 0))
        with self.assertRaises(ValueError):
            show_view(image, result, detections, "Heat map")

    def test_yolo_ground_truth_is_read_from_the_label_file(self) -> None:
        self.assertEqual(label_path_for(Path("data", "test", "images", "cell.jpg")),
                         Path("data", "test", "labels", "cell.txt"))
        with tempfile.TemporaryDirectory() as folder:
            labels = Path(folder) / "cell.txt"
            labels.write_text("1 0.5 0.5 0.2 0.5\n2 0.1 0.2 0.2 0.4\n")
            truth = read_ground_truth(labels, (100, 60), {0: "PC", 1: "RBC", 2: "WBC"})
        self.assertEqual([(box.label, box.box) for box in truth],
                         [("RBC", (40.0, 15.0, 60.0, 45.0)), ("WBC", (0.0, 0.0, 20.0, 24.0))])
        self.assertIsNone(read_ground_truth(Path(folder) / "missing.txt", (100, 60), {}))
        image = Image.new("L", (100, 60), 200)
        result = FakeYoloResult()
        compared = show_view(image, result, detections_from(result), DETECTION_VIEWS[3], truth)
        self.assertEqual(compared.mode, "RGB")
        with self.assertRaisesRegex(ValueError, "no YOLO label file"):
            show_view(image, result, detections_from(result), DETECTION_VIEWS[3], None)

    def test_unet_ground_truth_and_dice(self) -> None:
        self.assertEqual(mask_path_for(Path("TrayDataset", "XTest", "1005a.jpg")),
                         Path("TrayDataset", "yTest", "1005a.png"))
        self.assertIsNone(mask_path_for(Path("img", "coffee.png")))
        all_classes = UnetModel(Path("m.onnx"), {"classes": [f"c{k}" for k in range(43)]}, None)
        three_classes = UnetModel(Path("m.onnx"), {"classes": ["background", "tray", "food"]}, None)
        self.assertEqual(len(all_classes.colors), 43)
        self.assertEqual((all_classes.first_food, three_classes.first_food), (5, 2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mask.png"
            Image.fromarray(np.array([[0, 1, 5], [42, 2, 1]], dtype=np.uint8)).save(path)
            truth = read_tray_mask(path, (3, 2), all_classes.mask_lookup())
            merged = read_tray_mask(path, (3, 2), three_classes.mask_lookup())
        self.assertEqual(truth.tolist(), [[0, 1, 5], [42, 2, 1]])  # every mask class is a model class
        # 3 classes: background (also cutlery = 2) → 0, tray → 1, food (5 and up) → 2.
        self.assertEqual(merged.tolist(), [[0, 1, 2], [2, 0, 1]])
        binary = UnetModel(Path("m.onnx"), {"classes": ["not food", "food"]}, None)
        self.assertEqual(binary.mask_lookup()[[0, 1, 2, 5, 42]].tolist(), [0, 0, 0, 1, 1])
        self.assertIsNone(read_tray_mask(Path(folder) / "missing.png", (3, 2), all_classes.mask_lookup()))
        self.assertEqual(dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)), 1.0)
        prediction = np.array([[0, 1, 5], [5, 2, 1]])  # 42 taken for 5
        scores = class_dice(prediction, truth, all_classes.classes)
        self.assertEqual(scores, {"c1": 1.0, "c0": 1.0, "c2": 1.0, "c5": 2 * 1 / (1 + 2), "c42": 0.0})
        self.assertEqual(list(class_shares(prediction, all_classes.classes, 5)), ["c5"])
        image = Image.new("RGB", (3, 2))
        colors = all_classes.colors
        self.assertEqual(show_segmentation(image, prediction, all_classes.classes, colors, truth).mode, "RGB")
        self.assertEqual(show_segmentation(image, prediction, all_classes.classes, colors).mode, "RGB")

    def test_clip_classes_are_written_into_the_template(self) -> None:
        classes = read_classes("  two cats\n\nthree cats \n")
        self.assertEqual(classes, ["two cats", "three cats"])
        self.assertEqual(prompts(classes, "a photo of {}."), ["a photo of two cats.", "a photo of three cats."])
        for text in ("cat", "cat\ncat"):
            with self.assertRaises(ValueError):
                read_classes(text)
        with self.assertRaisesRegex(ValueError, "needs"):
            prompts(classes, "a photo")
        prediction = Prediction(classes, np.array([0.76, 0.24]))
        self.assertEqual(show_zero_shot(Image.new("L", (40, 30), 128), prediction, "a photo of {}.").mode, "RGB")

    def test_registry_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            ToolRegistry([GrayscaleTool(), GrayscaleTool()])


if __name__ == "__main__":
    unittest.main()
