"""One-class instance evaluation on identical, reviewed test or validation images."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon

from predict import inference_args, options
from src.common import digest, fresh, load_model, write_json
from src.data import parse_text, verified
from src.inference import Photo, infer
from tiling import iou

LEVELS = [x / 100 for x in range(50, 96, 5)]


def average_precision(records, total):
    if not total:
        return None
    if not records:
        return 0.0
    ordered = sorted(records, key=lambda t: -t[0])
    tp = np.cumsum([hit for _, hit in ordered])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / total
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.arange(101) / 100)
    return float(np.mean(np.append(envelope, 0.0)[indices]))


def pair_ids(gt, gap):
    idx = STRtree(gt)
    return [
        (i, int(j))
        for i, a in enumerate(gt)
        for j in idx.query(a, predicate="dwithin", distance=gap)
        if j > i
    ]


class Metrics:
    def __init__(self):
        self.total = 0
        self.records = {level: [] for level in LEVELS}
        self.matches = []
        self.pred = 0
        self.pairs = 0
        self.separated = 0

    def add(self, gt, items, pairs, conf):
        self.total += len(gt)
        lookup = STRtree(gt)
        available = {level: set() for level in LEVELS}
        hit_gt = set()
        for obj, score in sorted(items, key=lambda x: -x[1]):
            if score >= conf:
                self.pred += 1
            overlaps = sorted(
                ((iou(obj, gt[j]), int(j)) for j in lookup.query(obj)), reverse=True
            )
            for level, used in available.items():
                hit = None
                for ratio, j in overlaps:
                    if ratio < level:
                        break
                    if j not in used:
                        used.add(j)
                        hit = j
                        if level == 0.5 and score >= conf:
                            self.matches.append(ratio)
                            hit_gt.add(j)
                        break
                self.records[level].append((score, hit is not None))
        both = sum(i in hit_gt and j in hit_gt for i, j in pairs)
        self.pairs += len(pairs)
        self.separated += both
        return both

    def report(self):
        ap = [average_precision(self.records[t], self.total) for t in LEVELS]
        return {
            "precision": len(self.matches) / self.pred if self.pred else 0.0,
            "recall": len(self.matches) / self.total if self.total else None,
            "mAP50": ap[0],
            "mAP50_95": sum(ap) / len(ap) if self.total else None,
            "matched": len(self.matches),
            "gt": self.total,
            "predictions": self.pred,
            "mean_IoU_matched": sum(self.matches) / len(self.matches)
            if self.matches
            else None,
            "mean_Dice_matched": sum(2 * r / (1 + r) for r in self.matches)
            / len(self.matches)
            if self.matches
            else None,
            "IoU_per_GT": sum(self.matches) / self.total if self.total else None,
            "Dice_per_GT": sum(2 * r / (1 + r) for r in self.matches) / self.total
            if self.total
            else None,
            "adjacent_pairs": self.pairs,
            "separated_pairs": self.separated,
            "separated_fraction": self.separated / self.pairs if self.pairs else None,
        }


def evaluate_rows(data, rows, model, cls, task, settings, bands, gap, floor):
    boxes, masks = Metrics(), Metrics()
    details = []
    for row in rows:
        split, key = row["split"], row["id"]
        path = data / "images" / split / (key + Path(row["image"]).suffix.lower())
        labels = parse_text(data / "labels" / split / (key + ".txt"), polygons=True)
        with Photo(path, bands) as photo:
            truth = [
                Polygon([(x * photo.w, y * photo.h) for x, y in points])
                for points in labels
            ]
            pairs = pair_ids(truth, gap)
            config = dict(settings, conf=floor, priority_conf=settings["conf"])
            items = infer(photo, model, cls, task=task, **config)
        scores = [(item.geom, item.score) for item in items]
        cutoff = settings["conf"]
        box_pairs = boxes.add(
            [g.envelope for g in truth],
            [(g.envelope, s) for g, s in scores],
            pairs,
            cutoff,
        )
        mask_pairs = (
            masks.add(truth, scores, pairs, cutoff) if task == "segment" else None
        )
        count = sum(score >= cutoff for _, score in scores)
        details.append(
            {
                "image": row["image"],
                "id": key,
                "source": row["source"],
                "area": row["area"],
                "truth": len(truth),
                "predicted": count,
                "error": count - len(truth),
                "pairs": len(pairs),
                "box_pairs_separated": box_pairs,
                "mask_pairs_separated": mask_pairs,
            }
        )
    errors = [r["error"] for r in details]
    n = len(errors)
    summary = {
        "box": boxes.report(),
        "mask": masks.report() if task == "segment" else None,
        "count": {
            "images": n,
            "mae": sum(map(abs, errors)) / n,
            "rmse": math.sqrt(sum(e * e for e in errors) / n),
            "bias": sum(errors) / n,
            "exact": sum(e == 0 for e in errors) / n,
        },
    }
    return summary, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument(
        "--baseline", type=Path, help="Локальный детектор YOLOv8m с классом tree"
    )
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument(
        "--gap", type=float, default=3, help="Макс. зазор между кронами в пикселях"
    )
    p.add_argument("--floor", type=float, default=0.001)
    a = p.parse_args()
    settings = inference_args(a)
    if a.gap < 0 or not 0 <= a.floor <= settings["conf"]:
        p.error("Нужны gap >= 0 и 0 <= floor <= conf")
    rows = [r for r in verified(a.data) if r["split"] == a.split]
    if a.baseline and any(r["v8_seen"] != "no" for r in rows):
        p.error(
            "Сначала подтвердите независимость выборки от v8. Для каждой строки сравнения нужен v8_seen=no."
        )
    out = fresh(a.output, "evaluation")
    report = {
        "split": a.split,
        "settings": settings,
        "bands": a.bands,
        "gap": a.gap,
        "floor": a.floor,
        "manifest_sha": digest(a.data / "manifest.json"),
        "ids": [r["id"] for r in rows],
        "models": {},
    }
    for task, path in [("segment", a.weights), ("detect", a.baseline)]:
        if not path:
            continue
        model, cls = load_model(path, task)
        summary, details = evaluate_rows(
            a.data, rows, model, cls, task, settings, a.bands, a.gap, a.floor
        )
        report["models"][task] = {
            "weights": path.name,
            "sha256": digest(path),
            **summary,
        }
        with (out / (task + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=details[0].keys())
            writer.writeheader()
            writer.writerows(details)
        del model
    write_json(out / "metrics.json", report)
    print(out, json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
