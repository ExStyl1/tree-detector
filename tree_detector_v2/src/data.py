"""Read the original YOLO boxes without modifying their directory."""

import csv
import math
from pathlib import Path

from PIL import Image, ImageOps

from src.common import EXTS, digest, read_json


def label_name(relative):
    parts = list(Path(relative).parts)
    pos = [i for i, v in enumerate(parts[:-1]) if v.lower() == "images"]
    if not pos:
        raise ValueError(f"Нужна пара папок images и labels: {relative}")
    parts[pos[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def parse_text(path, polygons=False):
    items = []
    if not path.exists():
        raise ValueError(
            f"Нет разметки {path}. Для проверенного пустого кадра нужен пустой TXT."
        )
    for number, line in enumerate(path.read_text("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        cls, *values = line.split()
        nums = list(map(float, values))
        err = f"Некорректная строка {path}:{number}"
        if cls != "0" or not all(0 <= v <= 1 and math.isfinite(v) for v in nums):
            raise ValueError(err)
        if polygons:
            if len(nums) < 6 or len(nums) % 2:
                raise ValueError(err + ". Ожидается индивидуальный полигон.")
            items.append(list(zip(nums[::2], nums[1::2])))
        else:
            if len(nums) != 4:
                raise ValueError(err + ". Ожидается YOLO Detect.")
            x, y, w, h = nums
            if (
                min(w, h) <= 0
                or x - w / 2 < -1e-5
                or y - h / 2 < -1e-5
                or max(x + w / 2, y + h / 2) > 1.00001
            ):
                raise ValueError(err + ". Рамка выходит за границы.")
            items.append(
                [
                    max(0, x - w / 2),
                    max(0, y - h / 2),
                    min(1, x + w / 2),
                    min(1, y + h / 2),
                ]
            )
    return items


def inventory(root):
    root = Path(root).resolve()
    rows, found = [], set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTS:
            continue
        name = path.relative_to(root).as_posix()
        if "images" not in name.lower().split("/")[:-1]:
            continue
        label = root / label_name(name)
        if label in found:
            raise ValueError(f"Два изображения используют {label}")
        found.add(label)
        boxes = parse_text(label)
        with Image.open(path) as im:
            w, h = im.size
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
        rows.append({"image": name, "width": w, "height": h, "boxes": boxes})
    if not rows:
        raise ValueError("Проверьте путь к dataset_combined и структуру images/labels")
    return rows


def with_groups(root, manifest):
    rows = inventory(root)
    with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    meta = {r["image"].replace(chr(92), "/"): r for r in records}
    if len(meta) != len(records) or set(meta) != {r["image"] for r in rows}:
        raise ValueError("Манифест должен содержать ровно одну строку на каждый снимок")
    areas, seen = {}, {}
    for row in rows:
        path = Path(root) / row["image"]
        data = meta[row["image"]]
        for field in ["source", "area", "split", "v8_seen"]:
            row[field] = data[field].strip()
        area, split = row["area"].casefold(), row["split"]
        if (
            not row["source"]
            or not area
            or split not in {"train", "val", "test"}
            or row["v8_seen"] not in {"yes", "no", "unknown"}
        ):
            raise ValueError(f"Заполните source/area/split/v8_seen для {path}")
        if areas.setdefault(area, split) != split:
            raise ValueError(f"Участок {area} попал в разные группы")
        if split == "test" and row["v8_seen"] == "yes":
            raise ValueError(f"Этот снимок уже использовался при настройке v8: {path}")
        row["id"] = digest(path)
        row["label_sha"] = digest(Path(root) / label_name(row["image"]))
        if row["id"] in seen:
            raise ValueError(f"Дубли снимков: {path}, {seen[row['id']]}")
        seen[row["id"]] = path
    return rows


def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def validate_polygons(polys, w, h):
    from shapely.geometry import Polygon

    if not isinstance(polys, list):
        raise TypeError("Нужен список полигонов")
    shapes = []
    for idx, points in enumerate(polys, 1):
        if len(points) < 3 or any(
            len(pt) != 2 or not (0 <= pt[0] <= w and 0 <= pt[1] <= h) for pt in points
        ):
            raise ValueError(f"Проверьте границы маски {idx}")
        shape = Polygon(points)
        if not shape.is_valid or shape.area < 4 or shape.equals(shape.envelope):
            raise ValueError(
                f"Маска {idx}: самопересечение, слишком мала или совпадает с прямоугольником"
            )
        shapes.append(shape)
    from shapely import STRtree

    index = STRtree(shapes)
    for i, a in enumerate(shapes):
        for j in index.query(a):
            if (
                j < i
                and a.intersection(shapes[j]).area / min(a.area, shapes[j].area) > 0.90
            ):
                raise ValueError(f"Почти совпадающие кроны {j + 1} и {i + 1}")
    return shapes


def verified(root):
    """Check integrity and disjoint geography before training or comparing."""
    root = Path(root).resolve()
    meta = read_json(root / "manifest.json")
    areas, seen, paths = {}, set(), set()
    for row in meta:
        split, key = row["split"], row["id"]
        if not row["source"].strip() or not row["area"].strip():
            raise ValueError("Источник и территория обязательны")
        if (
            split not in ("train", "val", "test")
            or len(key) != 64
            or not all(c in "0123456789abcdef" for c in key)
        ):
            raise ValueError("Неверный идентификатор или группа")
        if key in seen or areas.setdefault(row["area"].casefold(), split) != split:
            raise ValueError("Утечка между группами или дубли")
        seen.add(key)
        img = root / "images" / split / (key + Path(row["image"]).suffix.lower())
        label = root / "labels" / split / (key + ".txt")
        if digest(img) != key or digest(label) != row["reviewed_sha"]:
            raise ValueError(f"Снимок или полигон изменён после проверки: {img}")
        paths.add(img)
    actual = {p for p in (root / "images").rglob("*") if p.is_file()}
    if any(p.suffix.lower() == ".npy" for p in actual):
        raise ValueError("Удалите сторонний кэш из набора перед запуском")
    if actual != paths or set(areas.values()) != {"train", "val", "test"}:
        raise ValueError("Набор отличается от проверенного манифеста")
    return meta
