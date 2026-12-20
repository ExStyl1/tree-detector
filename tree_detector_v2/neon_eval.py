"""Оценить сегментатор на фиксированных кадрах NEON по исходным рамкам деревьев."""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

import requests
from shapely.geometry import box

from download_models import NEON, profile
from evaluate import Metrics, pair_ids
from src.common import device, digest, fresh, load_model, read_json, write_json
from src.inference import Photo, infer

INDEX = Path(__file__).parent / "configs" / "neon.json"
EXTRA_INDEX = INDEX.with_name("neon_extra.json")
URL = "https://zenodo.org/api/records/5914554/files/evaluation.zip/content"


def fetch_tile(row):
    """Read one DEFLATE member from this fixed Zenodo archive, without the LiDAR files."""
    start = row["offset"]
    size = row["compressed_size"]
    # All local headers in the pinned release are shorter than 600 bytes.
    length = size + 600
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    with requests.get(URL, headers=headers, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise ValueError(
                "Сервер не поддерживает Range. Скачайте evaluation.zip вручную."
            )
        member = response.raw.read(length)
    if len(member) != length or member[:4] != b"PK\x03\x04":
        raise ValueError("Неожиданный заголовок ZIP")
    name_size, extra_size = struct.unpack_from("<HH", member, 26)
    if member[30 : 30 + name_size] != ("evaluation/RGB/" + row["file"]).encode():
        raise ValueError("Архив NEON изменён")
    at = 30 + name_size + extra_size
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    tile = decoder.decompress(member[at : at + size], 2 * 1024 * 1024)
    if not decoder.eof or hashlib.sha256(tile).hexdigest() != row["sha256"]:
        raise ValueError("Снимок NEON не прошёл проверку SHA-256")
    return tile


def prepare(rows, root, download):
    for row in rows:
        path = root / row["file"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"Нужен {path}. Для скачивания добавьте --download."
                )
            root.mkdir(parents=True, exist_ok=True)
            print("NEON", path.name, flush=True)
            data = fetch_tile(row)
            with path.open("xb") as out:
                out.write(data)
        if digest(path) != row["sha256"]:
            raise ValueError(
                f"Уже существующий файл {path} отличается от эталона. Он сохранён без изменений."
            )


def index_for(split):
    return EXTRA_INDEX if split == "extra" else INDEX


def calibration(metrics):
    """One-to-one matches are score ordered and stable for higher cutoffs on full frames."""
    if not metrics.total:
        raise ValueError("Для подбора порога нужны размеченные деревья")
    table = []
    for cutoff in [0.001] + [i / 100 for i in range(1, 100)]:
        hits = [hit for score, hit in metrics.records[0.5] if score >= cutoff]
        matched, n = sum(hits), len(hits)
        if not n:
            break
        table.append(
            {
                "conf": cutoff,
                "matched": matched,
                "predictions": n,
                "precision": matched / n,
                "recall": matched / metrics.total,
                "f1": 2 * matched / (metrics.total + n),
                "f2": 5 * matched / (4 * metrics.total + n),
            }
        )
    return {
        "best_f1": max(table, key=lambda r: r["f1"], default=None),
        "recall_at_precision_50": max(
            (r for r in table if r["precision"] >= 0.5),
            key=lambda r: (r["recall"], r["precision"]),
            default=None,
        ),
        "best_f2_at_precision_50": max(
            (r for r in table if r["precision"] >= 0.5),
            key=lambda r: (r["f2"], r["recall"]),
            default=None,
        ),
        "recall_at_precision_90": max(
            (r for r in table if r["precision"] >= 0.9),
            key=lambda r: (r["recall"], r["precision"]),
            default=None,
        ),
        "precision_at_recall_90": max(
            (r for r in table if r["recall"] >= 0.9),
            key=lambda r: (r["precision"], r["recall"]),
            default=None,
        ),
        "floor": table[0] if table else None,
    }


def score(rows, root, weights, conf, imgsz, backend, tta=False):
    model, cls = load_model(weights, "segment")
    boxes = Metrics()
    details = []
    settings = {
        "tile": 0,
        "imgsz": imgsz,
        "conf": 0.001,
        "priority_conf": conf,
        "tta": tta,
        "device": device(backend),
    }
    for row in rows:
        truth = [box(*coords) for coords in row["boxes"]]
        with Photo(root / row["file"]) as photo:
            items = infer(photo, model, cls, **settings)
        detections = [(item.geom.envelope, item.score) for item in items]
        before = len(boxes.matches)
        boxes.add(truth, detections, pair_ids(truth, 3), conf)
        count = sum(s >= conf for _, s in detections)
        details.append(
            {
                "file": row["file"],
                "site": row["site"],
                "truth": len(truth),
                "predicted": count,
                "matched": len(boxes.matches) - before,
                "error": count - len(truth),
            }
        )
    return {
        "dataset": "10.5281/zenodo.5914554",
        "split": rows[0]["split"],
        "weights_sha256": digest(weights),
        "index_sha256": digest(index_for(rows[0]["split"])),
        "settings": {
            "imgsz": imgsz,
            "tta": tta,
            "conf": conf,
            "floor": settings["conf"],
            "tile": 0,
            "device": settings["device"],
            "gap": 3,
        },
        "box": boxes.report(),
        **({"calibration": calibration(boxes)} if rows[0]["split"] == "val" else {}),
        "mask": None,
        "mae": sum(abs(r["error"]) for r in details) / len(details),
        "bias": sum(r["error"] for r in details) / len(details),
        "images": details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test", "extra"], default="val")
    p.add_argument(
        "--source",
        type=Path,
        help="Папка с исходными TIFF. По умолчанию datasets/neon/<split>",
    )
    p.add_argument(
        "--download", action="store_true", help="Скачать только выбранные TIFF с Zenodo"
    )
    p.add_argument(
        "--images-only", action="store_true", help="Подготовить снимки без инференса"
    )
    p.add_argument("--weights", type=Path, default=Path("models") / NEON)
    p.add_argument("--conf", type=float)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tta8", dest="tta", action="store_const", const="eight")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs"))
    args = p.parse_args()
    size, cutoff, tta = profile(args.weights.name)
    if args.conf is None:
        args.conf = cutoff
    if args.imgsz is None:
        args.imgsz = size
    if args.tta is None:
        args.tta = tta
    if not 0.001 <= args.conf <= 1:
        p.error("Допустимый порог 0.001–1")
    root = args.source or Path("datasets/neon") / args.split
    rows = [
        row
        for row in read_json(index_for(args.split))["images"]
        if row["split"] == args.split
    ]
    prepare(rows, root, args.download)
    print("Проверено снимков:", len(rows), root)
    if not args.images_only:
        report = score(
            rows, root, args.weights, args.conf, args.imgsz, args.device, args.tta
        )
        folder = fresh(args.output, "neon_" + args.split)
        write_json(folder / "metrics.json", report)
        print(
            folder,
            "Precision",
            round(report["box"]["precision"], 4),
            "Recall",
            round(report["box"]["recall"], 4),
            "Box mAP50",
            round(report["box"]["mAP50"], 4),
            "MAE",
            round(report["mae"], 2),
        )


if __name__ == "__main__":
    main()
