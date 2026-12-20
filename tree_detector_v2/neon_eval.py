"""Оценить сегментатор на фиксированных кадрах NEON по исходным рамкам деревьев."""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

import requests
from shapely.geometry import box

from download_models import NEON_CONF, NEON_SIZE
from evaluate import Metrics, pair_ids
from src.common import device, digest, fresh, load_model, read_json, write_json
from src.inference import Photo, infer

INDEX = Path(__file__).parent / "configs" / "neon.json"
URL = "https://zenodo.org/api/records/5914554/files/evaluation.zip/content"


def fetch_tile(row):
    """Read one DEFLATE member from this fixed Zenodo archive, without the LiDAR files."""
    start = row["offset"]
    size = row["compressed_size"]
    # All 15 local headers in the pinned release are shorter than 600 bytes.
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


def score(rows, root, weights, conf, imgsz, backend):
    model, cls = load_model(weights, "segment")
    boxes = Metrics()
    details = []
    settings = {
        "tile": 0,
        "imgsz": imgsz,
        "conf": 0.001,
        "priority_conf": conf,
        "device": device(backend),
    }
    for row in rows:
        truth = [box(*coords) for coords in row["boxes"]]
        with Photo(root / row["file"]) as photo:
            items = infer(photo, model, cls, **settings)
        detections = [(item.geom.envelope, item.score) for item in items]
        boxes.add(truth, detections, pair_ids(truth, 3), conf)
        count = sum(s >= conf for _, s in detections)
        details.append(
            {
                "file": row["file"],
                "site": row["site"],
                "truth": len(truth),
                "predicted": count,
                "error": count - len(truth),
            }
        )
    return {
        "dataset": "10.5281/zenodo.5914554",
        "split": rows[0]["split"],
        "weights_sha256": digest(weights),
        "index_sha256": digest(INDEX),
        "settings": {
            "imgsz": imgsz,
            "conf": conf,
            "floor": settings["conf"],
            "tile": 0,
            "device": settings["device"],
            "gap": 3,
        },
        "box": boxes.report(),
        "mask": None,
        "mae": sum(abs(r["error"]) for r in details) / len(details),
        "bias": sum(r["error"] for r in details) / len(details),
        "images": details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val", "test"], default="val")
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
    p.add_argument("--weights", type=Path, default=Path("models/yolo26m-seg-neon.pt"))
    p.add_argument("--conf", type=float, default=NEON_CONF)
    p.add_argument("--imgsz", type=int, default=NEON_SIZE)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs"))
    args = p.parse_args()
    if not 0.001 <= args.conf <= 1:
        p.error("Допустимый порог 0.001–1")
    root = args.source or Path("datasets/neon") / args.split
    rows = [row for row in read_json(INDEX)["images"] if row["split"] == args.split]
    prepare(rows, root, args.download)
    print("Проверено снимков:", len(rows), root)
    if not args.images_only:
        report = score(rows, root, args.weights, args.conf, args.imgsz, args.device)
        folder = fresh(args.output, "neon_" + args.split)
        write_json(folder / "metrics.json", report)
        print(
            folder,
            "Box mAP50",
            round(report["box"]["mAP50"], 4),
            "MAE",
            round(report["mae"], 2),
        )


if __name__ == "__main__":
    main()
