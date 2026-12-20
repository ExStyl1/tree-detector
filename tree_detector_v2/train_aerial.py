"""Восстановить обучающий набор вида сверху и повторить дообучение из релиза 2.3."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import yaml
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from download_models import NEON
from src.aerial_data import BAM_SHA, BAM_URL, MANIFEST, REPORTS, checked, fetch, prepare
from src.common import device, digest, fresh, load_model, write_json
from src.data import validate_polygons


def largest(geom):
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    return max(
        (g for g in geom.geoms if g.geom_type == "Polygon"),
        key=lambda p: p.area,
        default=None,
    )


def bam_polygons(annotations, side):
    bounds = box(0, 0, side, side)
    polys = []
    for coords, crowd in zip(
        annotations["segmentation"], annotations["iscrowd"], strict=True
    ):
        if crowd or not isinstance(coords, list):
            raise ValueError("Ожидается разметка отдельных крон BAMFORESTS")
        if not coords:
            continue
        pts = np.array(
            max(coords, key=len) if isinstance(coords[0], list) else coords
        ).reshape(-1, 2)
        if len(pts) < 3:
            continue
        p = largest(Polygon(pts).buffer(0))
        if not p or p.area <= 36:
            continue
        clipped = largest(p.intersection(bounds))
        if not clipped or clipped.area < max(25, (side / 400) ** 2 * 12):
            continue
        poly = translate(clipped, 0, 0).simplify(side / 400 * 0.75)
        if poly.area >= 5 and not poly.equals(poly.envelope):
            polys.append(list(poly.exterior.coords)[:-1])
    validate_polygons(polys, side, side)
    return polys


def rebuild_bam(root, rows, download):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Для сборки обучающей выборки установите pyarrow==26.0.1"
        ) from exc
    wanted = {r["tile"]: r for r in rows if r["dataset"] == "BAMForests"}
    archive = fetch(root / "BAMForests_train0.parquet", BAM_URL, BAM_SHA, download)
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=1):
        tile = batch.column("tile_name")[0].as_py()
        if tile not in wanted:
            continue
        record = wanted.pop(tile)
        data = batch.to_pylist()[0]
        side = record["side"]
        if data["fold"] != "train" or data["height"] != side or data["width"] != side:
            raise ValueError(tile)
        polys = bam_polygons(data["annotations"], side)
        if len(polys) != record["n"]:
            raise ValueError(f"Число полигонов изменилось у {tile}")
        txt = "".join(
            "0 " + " ".join(f"{v / side:.8f}" for pt in poly for v in pt) + "\n"
            for poly in polys
        )
        lab = root / "labels/train" / (record["key"] + ".txt")
        if not lab.exists():
            with lab.open("xb") as f:
                f.write(txt.encode())
        checked(lab, record["label_sha256"])
        with rasterio.MemoryFile(data["image"]["bytes"]) as mem, mem.open() as src:
            rgb = Image.fromarray(src.read([1, 2, 3]).transpose(1, 2, 0))
        expected = rgb.resize((400, 400), Image.Resampling.LANCZOS)
        png = root / "images/train" / (record["key"] + ".png")
        if not png.exists():
            with png.open("xb") as f:
                expected.save(f, format="PNG")
        # Different PNG compression backends may produce identical RGB data.
        with Image.open(png) as actual:
            if actual.size != expected.size or actual.tobytes() != expected.tobytes():
                raise ValueError(png)
    if wanted:
        raise FileNotFoundError(sorted(wanted))


def prepare_training(root, download):
    train = prepare(root, "train", download)
    val = prepare(root, "val", download)
    rebuild_bam(root, train, download)
    for rows, group in [(train, "train"), (val, "val")]:
        allowed = {r["key"] + ".png" for r in rows}
        actual = {p.name for p in (root / "images" / group).iterdir()}
        if allowed != actual:
            raise ValueError(
                f"Проверьте состав images/{group}. Используйте отдельную папку."
            )
        print(group, len(rows), "снимков,", sum(r["n"] for r in rows), "масок")
    config = {"train": "images/train", "val": "images/val", "names": {0: "tree"}}
    path = root / "data.yaml"
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            yaml.safe_dump(config, f)
    if yaml.safe_load(path.read_text("utf-8")) != config:
        raise ValueError(f"Другой набор в {root}. Выберите новую папку.")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("datasets/aerial23"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--weights", type=Path, default=Path("models") / NEON)
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    if any(v is not None and v < 1 for v in (args.epochs, args.batch)):
        p.error("epochs и batch должны быть положительными")
    config = prepare_training(args.data.resolve(), args.download)
    if args.prepare_only:
        return
    opts = yaml.safe_load((REPORTS / "params.yaml").read_text("utf-8"))
    opts["device"] = device(args.device)
    if args.device == "auto" and opts["device"] == "cpu":
        p.error("Нет CUDA. Для обучения на процессоре явно укажите --device cpu.")
    if args.epochs:
        opts["epochs"] = args.epochs
        opts["close_mosaic"] = min(opts["close_mosaic"], args.epochs - 1)
    if args.batch:
        opts["batch"] = args.batch
    model, _ = load_model(args.weights, "segment")
    if (
        type(model.model.model[-1]).__name__ != "Segment26"
        or model.model.yaml.get("scale") != "m"
    ):
        raise ValueError("Нужна YOLO26m-seg с классом tree")
    out = fresh(args.output, "aerial_train")
    write_json(
        out / "experiment.json",
        {
            "settings": opts,
            "weights_sha256": digest(args.weights),
            "manifest_sha256": digest(MANIFEST),
        },
    )
    model.train(
        data=str(config), project=str(out), name="aerial23", exist_ok=False, **opts
    )


if __name__ == "__main__":
    main()
