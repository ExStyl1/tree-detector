"""Draw a scaled view and export local instance crops with exact pixel offsets."""

import colorsys
import csv
import math

from PIL import Image, ImageDraw
from rasterio import Affine
from rasterio.features import rasterize
from shapely.affinity import affine_transform
from shapely.geometry import mapping

from src.common import write_json


def overlay(photo, crowns):
    original = photo.preview()
    marked = original.copy()
    draw = ImageDraw.Draw(marked, "RGBA")
    sx, sy = marked.width / photo.w, marked.height / photo.h
    for i, c in enumerate(crowns, 1):
        color = tuple(
            round(v * 255) for v in colorsys.hsv_to_rgb((0.29 + i * 0.618) % 1, 0.73, 1)
        )
        pts = [(x * sx, y * sy) for x, y in c.geom.exterior.coords]
        draw.polygon(pts, fill=color + (92,), outline=color + (255,), width=2)
        anchor = c.geom.representative_point()
        if c.geom.area * sx * sy > 650:
            x, y = anchor.x * sx, anchor.y * sy
            draw.text(
                (x, y),
                str(i),
                anchor="mm",
                fill="white",
                stroke_width=2,
                stroke_fill="#112d24",
                font_size=15,
            )
    return original, marked


def save_result(folder, photo, items, source, options):
    folder.mkdir(parents=True, exist_ok=False)
    masks = folder / "masks"
    masks.mkdir()
    original, marked = overlay(photo, items)
    original.save(folder / "original.jpg", quality=94)
    marked.save(folder / "result.jpg", quality=94)
    trees = []
    features = []
    ds = photo.ds
    with (folder / "trees.csv").open("w", newline="", encoding="utf-8-sig") as file:
        csvout = csv.writer(file)
        csvout.writerow(
            [
                "id",
                "confidence",
                "left",
                "top",
                "right_exclusive",
                "bottom_exclusive",
                "area_px",
                "mask",
            ]
        )
        for idx, c in enumerate(items, 1):
            a, b, d, e = c.geom.bounds
            x, y, r, t = math.floor(a), math.floor(b), math.ceil(d), math.ceil(e)
            bitmap = rasterize(
                [(c.geom, 255)],
                out_shape=(t - y, r - x),
                transform=Affine.translation(x, y),
                dtype="uint8",
            )
            path = f"masks/{idx:06d}.png"
            Image.fromarray(bitmap).save(folder / path)
            area = int((bitmap > 0).sum())
            csvout.writerow([idx, c.score, x, y, r, t, area, path])
            trees.append(
                {
                    "id": idx,
                    "confidence": c.score,
                    "bbox": [x, y, r, t],
                    "area_px": area,
                    "mask": path,
                    "geometry": mapping(c.geom),
                }
            )
            if ds is not None and ds.crs:
                from rasterio.warp import transform_geom

                m = ds.transform
                world = affine_transform(c.geom, [m.a, m.b, m.d, m.e, m.c, m.f])
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"id": idx, "score": c.score},
                        "geometry": transform_geom(ds.crs, "EPSG:4326", mapping(world)),
                    }
                )
    if ds is not None and ds.crs:
        write_json(
            folder / "trees.geojson",
            {"type": "FeatureCollection", "features": features},
        )
    write_json(
        folder / "results.json",
        {
            "image": source.name,
            "width": photo.w,
            "height": photo.h,
            "tree_count": len(trees),
            "trees": trees,
            "settings": options,
        },
    )
