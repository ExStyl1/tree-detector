"""Подготовить черновики SAM с подсказками старого детектора на train."""

from pathlib import Path

from generate_masks import generate, parser
from src.common import device, digest, load_model


def overlaps(a, b):
    """Reject a duplicate, a fragment or a group covering an existing tree."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    intersection = w * h
    return intersection >= 0.3 * (area_a + area_b - intersection) or (
        intersection >= 0.6 * min(area_a, area_b)
    )


class DetectorHints:
    def __init__(self, args):
        self.model, self.cls = load_model(args.v8, "detect")
        self.backend = device(args.device)
        self.config = {
            "v8_sha256": digest(args.v8),
            "sam_sha256": digest(args.sam),
            "imgsz": args.imgsz,
            "conf": args.conf,
            "class_id": self.cls,
        }

    def suggest(self, image, boxes):
        prediction = self.model.predict(
            source=image,
            device=self.backend,
            classes=[self.cls],
            imgsz=self.config["imgsz"],
            conf=self.config["conf"],
            max_det=1000,
            verbose=False,
            save=False,
        )[0].boxes
        candidates = zip(
            prediction.conf.tolist(), prediction.xyxyn.tolist(), strict=True
        )
        known = list(boxes)
        hints = []
        for score, box in sorted(candidates, reverse=True):
            x, y, right, bottom = box
            if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
                continue
            if not any(overlaps(box, other) for other in known):
                hints.append({"box": box, "confidence": score})
                known.append(box)
        return hints


def main(argv=None):
    p = parser(migration=True)
    p.description = __doc__
    p.add_argument(
        "--v8",
        type=Path,
        required=True,
        help="Локальный best.pt с классом tree (detect)",
    )
    p.add_argument(
        "--conf", type=float, default=0.6, help="Порог подсказок YOLOv8 (0.60)"
    )
    p.add_argument("--imgsz", type=int, default=1280, help="Размер входа YOLOv8 (1280)")
    a = p.parse_args(argv)
    if not (0 < a.conf < 1 and a.imgsz >= 32):
        p.error("Нужны 0 < conf < 1 и imgsz >= 32")
    if not a.sam.is_file():
        p.error(f"Скачайте официальные веса SAM: {a.sam}")
    generate(a, p, DetectorHints(a))


if __name__ == "__main__":
    main()
