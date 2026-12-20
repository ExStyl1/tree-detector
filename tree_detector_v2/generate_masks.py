"""Box-prompted SAM 2.1 drafts or external YOLO Segment annotations."""

import argparse
from pathlib import Path

import numpy as np

from src.common import device, read_json, write_json
from src.data import label_name, parse_text, read_rgb, validate_polygons, with_groups


def propose(sam, image, boxes, backend, batch):
    import cv2

    masks, warnings = [], []
    w, h = image.size
    for start in range(0, len(boxes), batch):
        prompts = (np.array(boxes[start : start + batch]) * [w, h, w, h]).tolist()
        result = sam.predict(
            source=image, bboxes=prompts, device=backend, verbose=False, save=False
        )[0]
        raw = [] if result.masks is None else result.masks.data.cpu().numpy()
        if len(raw) != len(prompts):
            warnings.append(
                f"Группа {start + 1}: SAM вернул {len(raw)} масок на {len(prompts)} рамок"
            )
        for index, m in enumerate(raw, start + 1):
            contours, _ = cv2.findContours(
                (m > 0.5).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                warnings.append(f"{index}: пустая маска")
                continue
            contour = max(contours, key=cv2.contourArea)
            if (
                sum(cv2.contourArea(c) for c in contours)
                > cv2.contourArea(contour) * 1.05
            ):
                warnings.append(f"{index}: несколько частей, оставлена крупнейшая")
            pts = cv2.approxPolyDP(
                contour, max(0.7, cv2.arcLength(contour, True) * 0.002), True
            ).reshape(-1, 2)
            pts = (pts * [w / m.shape[1], h / m.shape[0]]).tolist()
            try:
                shape = validate_polygons([pts], w, h)[0]
                if len(raw) == len(prompts):
                    from shapely.geometry import box

                    prompt = box(*prompts[index - start - 1])
                    common = shape.intersection(prompt).area
                    if common / shape.area < 0.80 or common / prompt.area < 0.15:
                        warnings.append(f"{index}: слабое соответствие рамке")
            except ValueError as e:
                warnings.append(f"{index}: {e}")
                continue
            masks.append(pts)
    return masks, warnings


def parser(migration=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--sam", type=Path, default=Path("models/sam2.1_t.pt"))
    if migration:
        p.set_defaults(segments=None)
    else:
        p.add_argument(
            "--segments",
            type=Path,
            help="Корень внешней разметки с зеркальной структурой labels",
        )
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--limit", type=int, help="Сколько новых снимков обработать за запуск"
    )
    p.add_argument("--batch", default=8, type=int)
    return p


def generate(a, p, teacher=None):
    if a.batch < 1 or (a.limit is not None and a.limit < 1):
        p.error("batch и limit должны быть положительными")
    rows = with_groups(a.source, a.manifest)
    root = a.project.resolve()
    if root.is_relative_to(a.source.resolve()):
        p.error("Проект проверки должен быть за пределами источника")
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    plan = {"root": str(a.source.resolve()), "rows": rows}
    if teacher is not None:
        plan["migration"] = teacher.config
        rows.sort(key=lambda row: row["split"] != "train")
    if index.exists():
        if read_json(index) != plan:
            p.error("Набор или параметры миграции изменились. Укажите новый --project.")
    else:
        write_json(index, plan)
    sam = None
    n = 0
    for row in rows:
        dst = root / (row["id"] + ".json")
        if dst.exists():
            continue
        w, h = row["width"], row["height"]
        warnings = []
        image = None
        suggestions = []
        if teacher is not None and row["split"] == "train":
            image = read_rgb(a.source / row["image"])
            suggestions = teacher.suggest(image, row["boxes"])
        prompts = row["boxes"] + [hint["box"] for hint in suggestions]
        if a.segments:
            shapes = parse_text(a.segments / label_name(row["image"]), polygons=True)
            polys = [[[x * w, y * h] for x, y in shape] for shape in shapes]
        elif prompts:
            if sam is None:
                if not a.sam.is_file():
                    p.error(f"Скачайте официальные веса SAM: {a.sam}")
                from ultralytics import SAM

                sam = SAM(str(a.sam.resolve()))
                backend = device(a.device)
            if image is None:
                image = read_rgb(a.source / row["image"])
            polys, warnings = propose(sam, image, prompts, backend, a.batch)
        else:
            polys = []
        try:
            validate_polygons(polys, w, h)
        except ValueError as exc:
            warnings.append(str(exc))
        if suggestions:
            warnings.append("Проверьте оранжевые рамки YOLOv8 и удалите ложные маски")
        if len(polys) != len(prompts):
            warnings.append("Количество полигонов и подсказок различается")
        write_json(
            dst,
            {
                "status": "draft",
                "polygons": polys,
                "warnings": warnings,
                "suggestions": suggestions,
            },
        )
        n += 1
        print(row["image"], len(polys), "масок", *warnings)
        if n == a.limit:
            break
    print("Новых черновиков:", n, "из", len(rows))


if __name__ == "__main__":
    cli = parser()
    generate(cli.parse_args(), cli)
