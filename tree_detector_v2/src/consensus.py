"""Combine independent views while keeping a real predicted mask per instance."""

from dataclasses import replace

import numpy as np
from shapely import STRtree
from shapely.affinity import scale

from tiling import at_seam


def unflip(crown, width, height, horizontal=True, vertical=False):
    """Mirror in the current tile, in the original pixel coordinate system."""
    left, top, right, bottom = crown.tile
    geom = scale(
        crown.geom,
        xfact=-1 if horizontal else 1,
        yfact=-1 if vertical else 1,
        origin=((left + right) / 2, (top + bottom) / 2),
    )
    return replace(crown, geom=geom, clipped=at_seam(geom, crown.tile, width, height))


def _agreement(bounds):
    """Pairwise IoU for a small group of candidate bounding boxes."""
    areas = (bounds[:, 2:] - bounds[:, :2]).prod(1)
    hi = np.minimum(bounds[:, None, 2:], bounds[:, 2:])
    lo = np.maximum(bounds[:, None, :2], bounds[:, :2])
    common = np.maximum(0, hi - lo).prod(2)
    return common / (areas[:, None] + areas - common)


def consensus(views):
    """One vote per view, anchored on the strongest remaining prediction.

    Missing views contribute zero. Keep the real polygon most consistent with
    the group, using detector scores as weights. Neighbours cannot link through
    another candidate because each match is made directly to the anchor.
    """
    pool = [(i, c) for i, row in enumerate(views) for c in row]
    if not pool:
        return []
    pool.sort(key=lambda pair: -pair[1].score)
    index = STRtree([c.geom for _, c in pool])
    bounds = np.array([c.geom.bounds for _, c in pool])
    areas = (bounds[:, 2:] - bounds[:, :2]).prod(1)
    weights = np.array([c.score for _, c in pool])
    used = set()
    output = []
    for i, (view, seed) in enumerate(pool):
        if i in used:
            continue
        group = [i]
        voters = {view}
        candidates = index.query(seed.geom)
        js = candidates[(candidates > i) & (weights[candidates] >= seed.score / 4)]
        if js.size:
            hi = np.minimum(bounds[i, 2:], bounds[js, 2:])
            lo = np.maximum(bounds[i, :2], bounds[js, :2])
            shared = (hi - lo).prod(1)
            iou = shared / (areas[i] + areas[js] - shared)
            for j in sorted(js[iou >= 0.5]):
                v, candidate = pool[j]
                if j in used or v in voters or seed.geom.disjoint(candidate.geom):
                    continue
                voters.add(v)
                group.append(j)
                used.add(j)
        score = 0.25 * seed.score + 0.75 * weights[group].sum() / len(views)
        best = seed
        if len(group) > 2:
            support = _agreement(bounds[group]) @ weights[group]
            best = pool[group[support.argmax()]][1]
        output.append(replace(best, score=float(score)))
    return output
