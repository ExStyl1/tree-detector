"""Publish only human-reviewed polygons into a new, immutable dataset version."""

import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

from src.common import digest, read_json, write_json
from src.data import label_name, parse_text, validate_polygons, verified


def export(project, output):
    index = read_json(project / "index.json")
    root = Path(index["root"])
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Нельзя записывать в исходный датасет")
    approved, excluded = [], []
    for row in index["rows"]:
        key = row["id"]
        path = project / (key + ".json")
        if not path.is_file():
            raise ValueError("Сгенерируйте все черновики: " + row["image"])
        item = read_json(path)
        if item["status"] == "excluded":
            excluded.append(row["image"])
            continue
        if item["status"] != "approved":
            raise ValueError("Проверьте все снимки: " + row["image"])
        img = root / row["image"]
        if (
            digest(img) != key
            or digest(root / label_name(row["image"])) != row["label_sha"]
        ):
            raise ValueError(f"Исходник изменился: {img}")
        w, h = row["width"], row["height"]
        polys = item["polygons"]
        if not polys and not item.get("empty"):
            raise ValueError("Подтвердите отсутствие деревьев")
        validate_polygons(polys, w, h)
        lines = []
        for poly in polys:
            lines.append(
                "0 " + " ".join(f"{x / w:.9f} {y / h:.9f}" for x, y in poly) + "\n"
            )
        approved.append((row, img, lines))
    if {r["split"] for r, _, lines in approved if lines} != {"train", "val", "test"}:
        raise ValueError("В каждой группе нужен хотя бы один снимок с деревьями")
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for row, img, lines in approved:
        split, key = row["split"], row["id"]
        dest = output / "images" / split / (key + img.suffix.lower())
        label = output / "labels" / split / (key + ".txt")
        dest.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img, dest)
        label.write_text("".join(lines), encoding="utf-8")
        parse_text(label, polygons=True)
        manifest.append(
            {
                **{k: v for k, v in row.items() if k != "boxes"},
                "count": len(lines),
                "reviewed_sha": digest(label),
            }
        )
    write_json(output / "manifest.json", manifest)
    verified(output)
    write_json(output / "excluded.json", excluded)
    data = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "tree"},
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), "utf-8")
    print("Группы и источники:", Counter((r["split"], r["source"]) for r in manifest))
    print("Исключено:", len(excluded), "Готово:", output)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    export(a.project, a.output)
