"""Проверить модель вида сверху на NEON и на ручных масках DeepTrees Halle."""

import argparse
from collections import defaultdict
from pathlib import Path

from shapely.geometry import Polygon, box

from download_models import AERIAL, profile
from evaluate import Metrics, pair_ids
from neon_eval import EXTRA_INDEX, INDEX
from src.aerial_data import MANIFEST, prepare
from src.common import device, digest, fresh, load_model, read_json, write_json
from src.data import parse_text
from src.inference import Photo, infer

TARGET = 0.90


def operating_point(tp, predicted, truth):
    precision = tp / predicted if predicted else 0.0
    recall = tp / truth if truth else 0.0
    return {
        "matched": tp,
        "gt": truth,
        "predictions": predicted,
        "missed": truth - tp,
        "unmatched": predicted - tp,
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (truth + predicted) if truth + predicted else 0.0,
        "meets_target": precision >= TARGET and recall >= TARGET,
    }


def choose_threshold(records, total):
    """Full-frame val only. A higher threshold retains a prefix of the matches."""
    table = []
    for t in [0.001] + [k / 100 for k in range(1, 100)]:
        keep = [hit for score, hit in records if score >= t]
        if not keep:
            break
        table.append(dict(conf=t, **operating_point(sum(keep), len(keep), total)))
    if not table:
        raise ValueError("На валидации нет ни одного предсказания")
    selected = max(
        table, key=lambda r: (min(r["precision"], r["recall"]), r["f1"], r["conf"])
    )
    strict = max(
        (r for r in table if r["precision"] >= TARGET),
        key=lambda r: (r["recall"], r["precision"]),
        default=None,
    )
    return {
        "selected": selected,
        "strict": strict,
        "points_checked": len(table),
        "criterion": "max min(precision, recall), then F1, then confidence",
    }


def ground_truth(row, root, neon):
    if row["dataset"] == "NEON":
        truth = [box(*coords) for coords in neon[row["tile"]]]
    else:
        side = row["pixels"]
        data = parse_text(
            root / "labels" / row["group"] / (row["key"] + ".txt"), polygons=True
        )
        truth = [Polygon([(x * side, y * side) for x, y in points]) for points in data]
    if len(truth) != row["n"]:
        raise ValueError(row["key"])
    return truth


def predict_rows(root, rows, model, cls, settings):
    neon = {
        r["file"]: r["boxes"]
        for idx in (INDEX, EXTRA_INDEX)
        for r in read_json(idx)["images"]
    }
    for row in rows:
        path = root / "images" / row["group"] / (row["key"] + ".png")
        if "calibration_sha256" in row:
            path = root / "calibration" / path.name
        with Photo(path) as photo:
            found = infer(photo, model, cls, **settings)
        truth = ground_truth(row, root, neon)
        yield row, truth, found


def summary(result, details):
    b = result.report()
    b.update(operating_point(b["matched"], b["predictions"], b["gt"]))
    b["mae"] = sum(abs(r["predictions"] - r["gt"]) for r in details) / len(details)
    return b


def score_rows(log, conf):
    boxes = defaultdict(Metrics)
    masks = Metrics()
    details = []
    for row, truth, items in log:
        ds = row["dataset"]
        refs = [p.envelope for p in truth]
        predictions = [(item.geom.envelope, item.score) for item in items]
        before = len(boxes[ds].matches)
        boxes[ds].add(refs, predictions, pair_ids(refs, 3), conf)
        if ds == "halle":
            masks.add(
                truth, [(i.geom, i.score) for i in items], pair_ids(truth, 3), conf
            )
        details.append(
            {
                "id": row["key"],
                "dataset": ds,
                "gt": len(truth),
                "predictions": sum(i.score >= conf for i in items),
                "matched": len(boxes[ds].matches) - before,
            }
        )
    combined = Metrics()
    for group in boxes.values():
        combined.total += group.total
        combined.matches.extend(group.matches)
        combined.pred += group.pred
        combined.pairs += group.pairs
        combined.separated += group.separated
        for level in combined.records:
            combined.records[level].extend(group.records[level])
    return {
        "combined_box": summary(combined, details),
        "by_source": {
            ds: summary(group, [r for r in details if r["dataset"] == ds])
            for ds, group in boxes.items()
        },
        "halle_mask": summary(masks, [r for r in details if r["dataset"] == "halle"])
        if masks.total
        else None,
        "images": details,
    }, combined


def evaluate(root, rows, weights, imgsz, tta, backend, conf, calibrate=False):
    split = rows[0]["group"]
    if any(r["group"] != split for r in rows) or (calibrate and split != "val"):
        raise ValueError("Для подбора порога разрешена только валидация")
    model, cls = load_model(weights, "segment")
    settings = {
        "tile": 0,
        "imgsz": imgsz,
        "tta": tta,
        "device": device(backend),
        "conf": 0.001,
    }
    log = list(predict_rows(root, rows, model, cls, settings))
    report, metrics = score_rows(log, conf)
    if calibrate:
        selection = choose_threshold(metrics.records[0.5], metrics.total)
        conf = selection["selected"]["conf"]
        report, _ = score_rows(log, conf)
        report["calibration"] = selection
    return dict(
        split=split,
        weights_sha256=digest(weights),
        manifest_sha256=digest(MANIFEST),
        settings={
            **settings,
            "conf": conf,
            "floor": 0.001,
            "match_iou": 0.5,
            "target": TARGET,
        },
        **report,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("models") / AERIAL)
    p.add_argument("--data", type=Path, default=Path("datasets/aerial23"))
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--calibrate", action="store_true", help="Подбор одного порога на val"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf", type=float)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tta8", dest="tta", action="store_const", const="eight")
    p.add_argument("--output", type=Path, default=Path("runs"))
    a = p.parse_args()
    if a.calibrate and (a.split != "val" or a.conf is not None):
        p.error("Используйте --calibrate со --split val без --conf")
    size, cutoff, tta = profile(a.weights.name)
    conf = a.conf if a.conf is not None else cutoff
    if not 0.001 <= conf <= 1:
        p.error("Порог должен быть в диапазоне 0.001–1")
    rows = prepare(a.data, a.split, a.download)
    report = evaluate(
        a.data,
        rows,
        a.weights,
        a.imgsz if a.imgsz is not None else size,
        tta if a.tta is None else a.tta,
        a.device,
        conf,
        a.calibrate,
    )
    out = fresh(a.output, "aerial_" + a.split) / "metrics.json"
    write_json(out, report)
    b = report["combined_box"]
    print(out)
    print(
        f"conf={report['settings']['conf']}  Precision={b['precision']:.2%}  Recall={b['recall']:.2%}  90/90={b['meets_target']}"
    )


if __name__ == "__main__":
    main()
