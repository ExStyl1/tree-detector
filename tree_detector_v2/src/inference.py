from pathlib import Path

import numpy as np
from PIL import Image
from rasterio import Affine
from rasterio.features import shapes
from rasterio.windows import Window
from shapely.geometry import box, shape

from src.consensus import consensus, unflip
from src.data import read_rgb
from tiling import Crown, at_seam, deduplicate, windows


class Photo:
    """Windowed GeoTIFF reader. Ordinary photos use Pillow and EXIF orientation."""

    def __init__(self, path, bands=(1, 2, 3)):
        self.ds = None
        if Path(path).suffix.lower() in {".tiff", ".tif"}:
            import rasterio

            self.ds = rasterio.open(path)
            self.w, self.h = self.ds.width, self.ds.height
            self.bands = (1, 1, 1) if self.ds.count == 1 else tuple(bands)
            if (
                len(self.bands) != 3
                or min(self.bands) < 1
                or max(self.bands) > self.ds.count
            ):
                self.ds.close()
                raise ValueError("Выберите три канала TIFF через --bands")
            self.levels = None
            if self.ds.dtypes[self.bands[0] - 1] != "uint8":
                sample = self.ds.read(
                    self.bands,
                    out_shape=(3, min(self.h, 768), min(self.w, 768)),
                    masked=True,
                )
                pixels = sample.compressed()
                if pixels.size:
                    self.levels = np.nanpercentile(pixels, [1, 99])
        else:
            self.photo = read_rgb(path)
            self.w, self.h = self.photo.size

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.ds is not None:
            self.ds.close()
        else:
            self.photo.close()

    def read(self, rect, size=None):
        if not self.ds:
            crop = self.photo.crop(rect)
            return crop.resize(size, Image.Resampling.LANCZOS) if size else crop
        x, y, x2, y2 = rect
        width, height = size or (x2 - x, y2 - y)
        raw = self.ds.read(
            self.bands,
            window=Window(x, y, x2 - x, y2 - y),
            out_shape=(3, height, width),
            masked=True,
        )
        if self.levels is not None:
            lo, hi = self.levels
            raw = (raw.astype("float32") - lo) * (255 / max(hi - lo, 1e-6))
        rgb = np.clip(np.nan_to_num(raw.filled(0)), 0, 255).astype("uint8")
        return Image.fromarray(np.moveaxis(rgb, 0, -1))

    def preview(self, limit=2400):
        factor = min(1, limit / max(self.w, self.h))
        return self.read(
            (0, 0, self.w, self.h),
            (max(1, round(self.w * factor)), max(1, round(self.h * factor))),
        )


def model_instances(result, tile, w, h, task, min_area):
    x, y, r, b = tile
    if not len(result.boxes):
        return
    if task == "segment" and result.masks is None:
        raise RuntimeError("Модель не вернула маски")
    scores = result.boxes.conf.tolist()
    boxes = result.boxes.xyxy.tolist()
    for k, score in enumerate(scores):
        if task == "detect":
            l, t, u, v = boxes[k]
            geom = box(l + x, t + y, u + x, v + y)
        else:
            mask = result.masks.data[k].cpu().numpy().astype("uint8")
            sx, sy = (r - x) / mask.shape[1], (b - y) / mask.shape[0]
            # Polygonize only the occupied rectangle, retaining full-image offsets.
            rows = np.flatnonzero(mask.any(axis=1))
            if not rows.size:
                continue
            cols = np.flatnonzero(mask.any(axis=0))
            mask = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            trans = Affine(sx, 0, x + sx * int(cols[0]), 0, sy, y + sy * int(rows[0]))
            parts = [
                shape(g)
                for g, value in shapes(mask, mask=mask > 0, transform=trans)
                if value
            ]
            if not parts:
                continue
            geom = max(parts, key=lambda p: p.area).simplify(
                0.6, preserve_topology=True
            )
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.geom_type == "MultiPolygon":
                geom = max(geom.geoms, key=lambda p: p.area)
        if geom.is_empty or geom.area < min_area:
            continue
        yield Crown(geom, float(score), tile, at_seam(geom, tile, w, h))


def view_modes(tta):
    modes = [None]
    if tta:
        modes.append(Image.Transpose.FLIP_LEFT_RIGHT)
    if tta == "eight":
        modes.extend([Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.ROTATE_180])
    return modes


def infer(
    photo,
    model,
    cls,
    *,
    device,
    task="segment",
    tile=1280,
    overlap=0.25,
    imgsz=1024,
    conf=0.3,
    iou=0.65,
    merge_iou=0.45,
    min_area=16,
    max_det=1000,
    progress=None,
    priority_conf=0.0,
    tta=False,
):
    if (
        imgsz < 32
        or imgsz % 32
        or not (0 <= conf <= 1 and 0 < iou <= 1)
        or min_area < 0
        or max_det < 1
    ):
        raise ValueError("Проверьте imgsz (кратно 32), conf, iou, min-area, max-det")
    rects = list(windows(photo.w, photo.h, tile, overlap))
    items = []
    for step, rect in enumerate(rects):
        crop = photo.read(rect)
        # Each candidate contributing to a retained group scores at least
        # a quarter of its anchor. Use the same lower bound in AP evaluation.
        floor = min(conf, max(0.001, conf / 4)) if tta else conf
        sizes = (imgsz, max(imgsz + 32, 32 * round(imgsz / 24))) if tta else (imgsz,)
        views = []
        for size in sizes:
            for flip in view_modes(tta):
                result = model.predict(
                    source=crop.transpose(flip) if flip is not None else crop,
                    conf=floor,
                    classes=[cls],
                    imgsz=size,
                    iou=iou,
                    device=device,
                    retina_masks=True,
                    max_det=max_det,
                    verbose=False,
                    save=False,
                    nms=True,
                )[0]
                found = list(
                    model_instances(result, rect, photo.w, photo.h, task, min_area)
                )
                if flip is not None:
                    found = [
                        unflip(
                            c,
                            photo.w,
                            photo.h,
                            horizontal=flip != Image.Transpose.FLIP_TOP_BOTTOM,
                            vertical=flip != Image.Transpose.FLIP_LEFT_RIGHT,
                        )
                        for c in found
                    ]
                if tta:
                    found = deduplicate(found, merge_iou)
                views.append(found)
        if tta:
            items.extend(c for c in consensus(views) if c.score >= conf)
        else:
            items.extend(views[0])
        if progress:
            progress((step + 1) / len(rects))
    return deduplicate(items, merge_iou, priority_conf)
