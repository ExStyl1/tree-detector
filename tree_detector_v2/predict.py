"""Predict individual tree crowns using trained segmentation weights."""

import argparse
from pathlib import Path

from src.common import EXTS, device, fresh, load_model
from src.inference import Photo, infer
from visualize import save_result


def options(parser):
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tile", type=int, default=1280, help="0 отключает тайлы")
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--merge-iou", type=float, default=0.45)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--bands", type=int, nargs=3, default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=Path("runs"))


def inference_args(a):
    return {
        "device": device(a.device),
        "tile": a.tile,
        "overlap": a.overlap,
        "imgsz": a.imgsz,
        "conf": a.conf,
        "iou": a.iou,
        "merge_iou": a.merge_iou,
        "min_area": a.min_area,
        "max_det": a.max_det,
    }


def run_one(source, folder, model, cls, settings, bands, progress=None):
    with Photo(source, bands) as photo:
        crowns = infer(photo, model, cls, progress=progress, **settings)
        save_result(
            folder,
            photo,
            crowns,
            source,
            dict(settings, bands=bands, weights=Path(model.ckpt_path).name),
        )
    return len(crowns)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    options(p)
    a = p.parse_args()
    files = (
        sorted(
            f for f in a.source.iterdir() if f.is_file() and f.suffix.lower() in EXTS
        )
        if a.source.is_dir()
        else [a.source]
    )
    if not files or not files[0].is_file():
        p.error("Нет изображений")
    model, cls = load_model(a.weights, "segment")
    settings = inference_args(a)
    root = fresh(a.output, "predict")
    print(root)
    failed = 0
    for path in files:
        try:
            count = run_one(path, root / path.name, model, cls, settings, a.bands)
            print(path.name, count)
        except (ValueError, OSError) as exc:
            print(path.name, exc)
            failed += 1
    if failed:
        raise SystemExit(2)
