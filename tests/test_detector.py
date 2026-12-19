import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

import detector
import weights
from detector import TreeDetector, image_files
from main import main


def predictions(*rows):
    return [
        SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=SimpleNamespace(tolist=lambda: [bbox for bbox, _ in rows]),
                conf=SimpleNamespace(tolist=lambda: [score for _, score in rows]),
            )
        )
    ]


class TempTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"


class DetectorTests(TempTest):
    def setUp(self):
        super().setUp()
        self.model = MagicMock(task="detect", names={0: "Tree house", 7: "tree"})
        self.model.predict.return_value = predictions(
            ([10.3, 0, 162.9, 190], 0.94), ([230, 51, 402, 201], 0.87)
        )
        loader = patch.object(detector, "_load_model", return_value=self.model)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.engine = TreeDetector(conf=0.4, imgsz=640)
        self.photo = Image.new("RGB", (400, 200), "white")

    def test_boxes_confidence_and_model_settings(self):
        trees = self.engine.detect(self.photo)
        self.assertEqual(
            trees,
            [
                {"id": 1, "bbox": [10, 0, 163, 190], "confidence": 0.94},
                {"id": 2, "bbox": [230, 51, 399, 199], "confidence": 0.87},
            ],
        )
        options = self.model.predict.call_args.kwargs
        self.assertEqual(
            (options["classes"], options["conf"], options["imgsz"]), ([7], 0.4, 640)
        )

    def test_render_does_not_modify_source(self):
        original = self.photo.tobytes()
        boxes = self.engine.detect(self.photo)
        with patch.object(detector.ImageDraw.ImageDraw, "text") as text:
            marked = self.engine.draw_boxes(self.photo, boxes)
        self.assertEqual(
            [c.args[1] for c in text.call_args_list], ["Дерево 94%", "Дерево 87%"]
        )
        self.assertTrue(all(c.args[0][1] >= 0 for c in text.call_args_list))
        self.assertEqual(marked.getpixel((10, 110)), (0, 240, 90))
        self.assertEqual(self.photo.tobytes(), original)

    def test_all_supported_extensions_and_names(self):
        for suffix in detector.SUPPORTED:
            self.photo.save(self.root / ("Берёза" + suffix.upper()))
        (self.root / "skip.txt").write_text("test")
        result = self.engine.process(self.root, self.output)
        self.assertEqual(len(result), len(detector.SUPPORTED))
        self.loader.assert_called_once()
        self.assertEqual(
            json.loads((self.output / "results.json").read_text("utf-8")), result
        )
        for row in result:
            with Image.open(self.output / "images" / row["image"]) as img:
                self.assertEqual(img.size, self.photo.size)
                self.assertEqual(row["tree_count"], 2)

    def test_exif_orientation(self):
        path = self.root / "portrait.jpg"
        exif = Image.Exif()
        exif[274] = 6
        self.photo.save(path, exif=exif)
        original = path.read_bytes()
        self.engine.process(path, self.output)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.model.predict.call_args.kwargs["source"].size, (200, 400))
        with Image.open(self.output / "images" / path.name) as img:
            self.assertEqual(img.size, (200, 400))

    def test_no_detections(self):
        self.model.predict.return_value = predictions()
        self.photo.save(self.root / "empty.png")
        result = self.engine.process(self.root, self.output)
        self.assertEqual(result, [{"image": "empty.png", "tree_count": 0, "trees": []}])
        with Image.open(self.output / "images" / "empty.png") as img:
            self.assertEqual(img.tobytes(), self.photo.tobytes())

    def test_skip_bad_file_and_report_partial_success(self):
        self.photo.save(self.root / "ok.png")
        (self.root / "bad.jpg").write_bytes(b"broken")
        with (
            self.assertLogs("detector", level="WARNING") as log,
            redirect_stdout(StringIO()),
        ):
            code = main(["--source", str(self.root), "--output", str(self.output)])
        self.assertEqual(code, 2)
        self.assertIn("bad.jpg", log.output[0])
        self.assertTrue((self.output / "images" / "ok.png").exists())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            image_files(self.root)
        with self.assertRaises(FileNotFoundError):
            image_files(self.root / "missing.jpg")
        bad = self.root / "bad.jpg"
        bad.write_bytes(b"broken")
        with self.assertLogs("detector"), self.assertRaises(ValueError):
            self.engine.process(bad, self.output)
        with redirect_stderr(StringIO()):
            self.assertEqual(main(["--source", str(self.root / "none")]), 1)

    def test_reject_overwriting_input(self):
        folder = self.output / "images"
        folder.mkdir(parents=True)
        self.photo.save(folder / "original.png")
        with self.assertRaises(ValueError):
            self.engine.process(folder, self.output)

    def test_invalid_options_and_model(self):
        for options in ({"conf": 1.01}, {"conf": -0.1}, {"imgsz": 33}, {"imgsz": 0}):
            with self.assertRaises(ValueError):
                TreeDetector(**options)
        self.model.names = {0: "potted plant", 1: "Tree house"}
        with self.assertRaisesRegex(ValueError, "Tree"):
            TreeDetector()


class WeightTests(TempTest):
    def test_download_once_and_verify_cache(self):
        path = self.root / "weights.pt"
        content = b"test model"
        with (
            patch.object(weights, "DEFAULT_WEIGHTS", path),
            patch.object(weights, "SHA256", sha256(content).hexdigest()),
            patch.object(weights.requests, "get") as get,
        ):
            get.return_value.__enter__.return_value.iter_content.return_value = [
                content
            ]
            self.assertEqual(weights.get_weights(), path)
            self.assertEqual(weights.get_weights(), path)
            get.assert_called_once()
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                weights.get_weights()

    def test_bad_download_leaves_no_partial_file(self):
        with (
            patch.object(weights, "DEFAULT_WEIGHTS", self.root / "file.pt"),
            patch.object(weights.requests, "get") as get,
        ):
            get.return_value.__enter__.return_value.iter_content.return_value = [
                b"invalid"
            ]
            with self.assertRaises(ValueError):
                weights.get_weights()
        self.assertEqual(list(self.root.iterdir()), [])


@unittest.skipUnless(os.getenv("TREE_DETECTOR_INTEGRATION") == "1", "нужны веса YOLO")
class RealModelTest(TempTest):
    def test_real_images(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        engine = TreeDetector(device="cpu")
        results = engine.process(examples, self.output)
        self.assertEqual(
            {r["image"]: r["tree_count"] for r in results},
            {"field.jpg": 1, "fort-ord.jpg": 2},
        )
        self.assertEqual(engine.detect(Image.new("RGB", (640, 480), "white")), [])
