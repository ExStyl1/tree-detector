"""Поиск деревьев на фотографиях и сохранение результатов."""

import json
import logging
from pathlib import Path
from typing import TypedDict

from PIL import Image, ImageDraw, ImageFont, ImageOps

from weights import get_weights

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
GREEN = "#00f05a"
LOGGER = logging.getLogger(__name__)


class Tree(TypedDict):
    id: int
    bbox: list[int]
    confidence: float


class ImageResult(TypedDict):
    image: str
    tree_count: int
    trees: list[Tree]


def image_files(source: str | Path) -> list[Path]:
    """Для папки берём только изображения верхнего уровня."""
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.suffix.lower() in SUPPORTED and p.is_file()
        )
        if not files:
            raise ValueError(f"В папке нет поддерживаемых изображений: {path}")
        return files
    if not path.is_file():
        raise FileNotFoundError(f"Файл или папка не найдены: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Неподдерживаемый формат: {path.suffix}")
    return [path]


def _read(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def _load_model(weights):
    # Отложенный импорт позволяет читать справку и запускать тесты без PyTorch.
    from ultralytics import YOLO

    return YOLO(str(get_weights(weights)))


def _font(size: int, custom: str | Path | None) -> ImageFont.FreeTypeFont:
    names = (
        [str(custom)]
        if custom
        else [
            "DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "arialbd.ttf",
            "LiberationSans-Bold.ttf",
        ]
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise OSError("Не найден шрифт. Укажите путь к TTF с кириллицей через --font.")


class TreeDetector:
    """Один экземпляр модели для всех фотографий."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        conf: float = 0.35,
        imgsz: int = 1280,
        device: str | None = None,
        font: str | Path | None = None,
    ):
        if not 0 <= conf <= 1:
            raise ValueError("Порог --conf должен быть от 0 до 1.")
        if imgsz < 32 or imgsz % 32:
            raise ValueError("Размер --imgsz должен быть положительным и кратным 32.")
        self.conf, self.imgsz, self.device, self.font = conf, imgsz, device, font
        self.model = _load_model(weights)
        self.tree_id = next(
            (
                i
                for i, name in self.model.names.items()
                if name.strip().casefold() == "tree"
            ),
            None,
        )
        if self.tree_id is None or self.model.task != "detect":
            raise ValueError(
                "Нужна модель детекции с классом Tree. Проверьте файл весов."
            )

    def detect(self, image: str | Path | Image.Image) -> list[Tree]:
        """Найти деревья без записи файлов. Координаты отсчитываются от левого верхнего угла."""
        if not isinstance(image, Image.Image):
            image = _read(Path(image).expanduser())
        elif image.mode != "RGB":
            image = image.convert("RGB")
        result = self.model.predict(
            source=image,
            classes=[self.tree_id],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            save=False,
        )[0]
        trees: list[Tree] = []
        for coords, score in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True
        ):
            x1, y1, x2, y2 = map(round, coords)
            box = [
                max(0, x1),
                max(0, y1),
                min(image.width - 1, x2),
                min(image.height - 1, y2),
            ]
            if box[0] < box[2] and box[1] < box[3]:
                trees.append(
                    {"id": len(trees) + 1, "bbox": box, "confidence": float(score)}
                )
        return trees

    def draw_boxes(self, image: Image.Image, trees: list[Tree]) -> Image.Image:
        """Вернуть размеченную копию в той же системе координат."""
        canvas = image.convert("RGB")
        if not trees:
            return canvas
        draw = ImageDraw.Draw(canvas)
        width, height = canvas.size
        size = max(10, min(width // 9, max(16, round(min(width, height) / 34))))
        font = _font(size, self.font)
        stroke, pad = max(2, size // 6), max(2, size // 5)
        for tree in trees:
            draw.rectangle(tree["bbox"], outline=GREEN, width=stroke)
        occupied = []
        for tree in trees:
            x1, y1, x2, y2 = tree["bbox"]
            label = f"Дерево {tree['confidence']:.0%}"
            l, t, r, b = draw.textbbox((0, 0), label, font=font)
            w, h = r - l + 2 * pad, b - t + 2 * pad
            # Сначала пробуем поставить подпись над рамкой, затем у других углов.
            candidates = [
                (max(0, min(x, width - w)), y)
                for y in (y1 - h, y1 + stroke, y2 - h - stroke, y2 + 1)
                for x in (x1, x2 - w)
                if 0 <= y <= height - h
            ]
            x, y = next(
                (
                    (x, y)
                    for x, y in candidates
                    if all(
                        x + w <= a or y + h <= c or x >= d or y >= e
                        for a, c, d, e in occupied
                    )
                ),
                candidates[0] if candidates else (0, 0),
            )
            occupied.append((x, y, x + w, y + h))
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill="#006735")
            draw.text((x + pad - l, y + pad - t), label, fill="white", font=font)
        return canvas

    def process(
        self, source: str | Path, output: str | Path = "output"
    ) -> list[ImageResult]:
        """Сохранить размеченные копии и JSON. Пропустить повреждённые снимки."""
        paths = image_files(source)
        root = Path(output).expanduser()
        images = root / "images"
        if any(p.resolve() == (images / p.name).resolve() for p in paths):
            raise ValueError(
                "Папка результатов совпадает с исходной. Измените --output."
            )
        images.mkdir(parents=True, exist_ok=True)
        results: list[ImageResult] = []
        for path in paths:
            try:
                photo = _read(path)
            except (
                OSError,
                SyntaxError,
                ValueError,
                Image.DecompressionBombError,
            ) as exc:
                LOGGER.warning("Пропущен файл %s (%s)", path.name, exc)
                continue
            trees = self.detect(photo)
            marked = self.draw_boxes(photo, trees)
            marked.save(images / path.name, quality=95, subsampling=0)
            results.append(
                {"image": path.name, "tree_count": len(trees), "trees": trees}
            )
        if not results:
            raise ValueError("Не удалось прочитать ни одного изображения.")
        (root / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return results
