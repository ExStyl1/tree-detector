"""Predict individual tree crowns using trained segmentation weights."""

import argparse
from pathlib import Path

from download_models import AERIAL, NEON, NEON21, V8, profile
from src.common import EXTS, device, fresh, load_model
from src.inference import Photo, infer
from visualize import save_detections, save_result


def options(parser, *, require_weights=True):
    parser.add_argument(
        "--weights",
        type=Path,
        required=require_weights,
        default=Path("models") / AERIAL,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--tile",
        type=int,
        help="0 отключает тайлы, по умолчанию Aerial 512, NEON 400, другие модели 1280",
    )
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument(
        "--imgsz",
        type=int,
        help="Размер входа, кратный 32. По умолчанию берётся из профиля весов.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        help="Порог уверенности. Без флага применяется профиль весов.",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Четыре прохода по каждому тайлу, два масштаба и отражение. Отключить через --no-tta.",
    )
    parser.add_argument(
        "--tta8",
        dest="tta",
        action="store_const",
        const="eight",
        help="Восемь проходов по тайлу, включая отражение по вертикали и поворот на 180°.",
    )
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--merge-iou", type=float, default=0.45)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--bands", type=int, nargs=3, default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=Path("runs"))


def inference_args(a):
    neon = a.weights.name in (NEON, NEON21)
    size, conf, tta = profile(a.weights.name)
    tile = 512 if a.weights.name == AERIAL else (400 if neon else 1280)
    return {
        "device": device(a.device),
        "tile": a.tile if a.tile is not None else tile,
        "overlap": a.overlap,
        "imgsz": a.imgsz if a.imgsz is not None else size,
        "conf": a.conf if a.conf is not None else conf,
        "tta": tta if a.tta is None else a.tta,
        "iou": a.iou,
        "merge_iou": a.merge_iou,
        "min_area": a.min_area,
        "max_det": a.max_det,
    }


def run_one(
    source, folder, model, cls, settings, bands, progress=None, *, task="segment"
):
    with Photo(source, bands) as photo:
        crowns = infer(photo, model, cls, task=task, progress=progress, **settings)
        save = save_detections if task == "detect" else save_result
        save(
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
    p.add_argument(
        "--detect",
        action="store_true",
        help="Запустить детектор YOLOv8 вместо сегментации",
    )
    options(p, require_weights=False)
    p.set_defaults(weights=None)
    a = p.parse_args()
    task = "detect" if a.detect else "segment"
    if a.weights is None:
        a.weights = Path("models") / (V8 if a.detect else AERIAL)
    files = (
        sorted(
            f for f in a.source.iterdir() if f.is_file() and f.suffix.lower() in EXTS
        )
        if a.source.is_dir()
        else [a.source]
    )
    if not files or not files[0].is_file():
        p.error("Нет изображений")
    if not a.weights.is_file():
        preset = "v8" if a.detect else "aerial"
        p.error(
            f"Сначала выполните python download_models.py --preset {preset} или укажите --weights."
        )
    model, cls = load_model(a.weights, task)
    settings = inference_args(a)
    root = fresh(a.output, "predict")
    print(root)
    failed = 0
    for path in files:
        try:
            count = run_one(
                path, root / path.name, model, cls, settings, a.bands, task=task
            )
            print(path.name, count)
        except (ValueError, OSError) as exc:
            print(path.name, exc)
            failed += 1
    if failed:
        raise SystemExit(2)
