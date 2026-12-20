"""Overlapping windows and instance matching, all coordinates in original pixels."""

from dataclasses import dataclass, replace

from shapely import STRtree
from shapely.geometry import Polygon, box


@dataclass(frozen=True)
class Crown:
    geom: Polygon
    score: float
    tile: tuple = ()
    clipped: bool = False


def windows(w, h, tile=1280, overlap=0.25):
    if tile < 0 or not 0 <= overlap < 0.9:
        raise ValueError("tile >= 0, 0 <= overlap < 0.9")
    if tile == 0:
        yield (0, 0, w, h)
        return

    def axis(size):
        step = max(1, round(tile * (1 - overlap)))
        n = max(0, (size - tile + step - 1) // step)
        return [round(i * (size - tile) / n) for i in range(n + 1)] if n else [0]

    for y in axis(h):
        for x in axis(w):
            yield x, y, min(x + tile, w), min(y + tile, h)


def at_seam(geom, tile, w, h):
    x, y, x2, y2 = tile
    a, b, c, d = geom.bounds
    return (
        (x > 0 and a <= x + 2)
        or (y > 0 and b <= y + 2)
        or (x2 < w and c >= x2 - 2)
        or (y2 < h and d >= y2 - 2)
    )


def iou(a, b):
    area = a.intersection(b).area
    return area / max(a.area + b.area - area, 1e-10)


def deduplicate(items, threshold=0.45, priority_conf=0.0):
    """Prefer complete crowns. Compare real polygons, not overlapping envelopes."""
    if not 0 < threshold <= 1:
        raise ValueError("merge-iou должен быть от 0 (не включая) до 1")
    order = sorted(
        items,
        key=lambda c: (c.score < priority_conf, c.clipped, -c.score, -c.geom.area),
    )
    index = STRtree([c.geom for c in order])
    used = set()
    output = []
    for i, ref in enumerate(order):
        if i in used:
            continue
        result = ref
        # No transitive suppression through a third, neighbouring tree.
        for j in sorted(index.query(ref.geom)):
            if j <= i or j in used:
                continue
            candidate = order[j]
            a, b = ref.geom, candidate.geom
            inter = a.intersection(b).area
            if inter <= 0:
                continue
            same = ref.tile == candidate.tile
            score = inter / (a.area + b.area - inter)
            clipped = not same and (ref.clipped or candidate.clipped)
            duplicate = score >= threshold or (
                clipped and inter / min(a.area, b.area) >= 0.78
            )
            if not duplicate and clipped and ref.clipped and candidate.clipped:
                common = box(*ref.tile).intersection(box(*candidate.tile))
                # Both truncated pieces must agree inside the shared strip.
                duplicate = (
                    inter / min(a.area, b.area) > 0.16
                    and iou(a.intersection(common), b.intersection(common)) >= 0.75
                )
            if not duplicate:
                continue
            if (
                not same
                and ref.clipped
                and candidate.clipped
                and candidate.score >= priority_conf
            ):
                joined = result.geom.union(b)
                if joined.geom_type == "Polygon":
                    result = replace(result, geom=joined)
            used.add(j)
        output.append(result)
    return sorted(output, key=lambda x: -x.score)
