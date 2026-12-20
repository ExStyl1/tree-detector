import argparse
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon, box

import neon_eval
import predict
from download_models import NEON, NEON21, NEON_CONF, NEON_SIZE, NEON_TTA
from evaluate import Metrics
from src.common import read_json
from src.consensus import consensus, unflip
from src.inference import Photo, infer, model_instances
from tiling import Crown


def test_neon22_disjoint_geographic_splits():
    base = read_json(neon_eval.INDEX)["images"]
    extra = read_json(neon_eval.EXTRA_INDEX)["images"]
    samples = read_json(Path(__file__).parents[1] / "docs/neon22/samples.json")
    train = samples["train"]
    assert len(train) == 134 and sum(r["masks"] for r in train) == 5006
    assert len({(r["source"], r["x"], r["y"]) for r in train}) == len(train)
    assert len(extra) == 9 and sum(len(r["boxes"]) for r in extra) == 601
    assert all(r["split"] == "extra" for r in extra)
    assert len({r["sha256"] for r in base + extra}) == len(base + extra)
    groups = [{r["site"] for r in train}]
    for split in ("val", "test", "extra"):
        sites = {r["site"] for r in base + extra if r["split"] == split}
        assert sites and all(sites.isdisjoint(other) for other in groups)
        groups.append(sites)
    assert {r["source"] for r in samples["val"]} == {
        r["file"] for r in base if r["split"] == "val"
    }


def test_reflection_respects_tile_offset_and_external_boundary():
    c = Crown(box(160, 12, 180, 40), 0.84, (100, 0, 180, 50), False)
    flipped = unflip(c, 180, 60)
    assert flipped.geom.bounds == (100, 12, 120, 40) and flipped.clipped
    assert unflip(flipped, 180, 60) == c


def test_keep_real_polygon_and_penalize_missing_votes():
    a = Crown(Polygon([(0, 0), (10, 0), (12, 6), (10, 10), (0, 8)]), 0.8)
    b = Crown(box(0, 0, 10, 10), 0.6)
    alone = Crown(box(25, 0, 35, 10), 0.9)
    result = sorted(
        consensus([[a, alone], [b], [b], []]), key=lambda c: c.geom.bounds[0]
    )
    assert len(result) == 2
    assert result[0].geom == b.geom
    assert result[0].score == pytest.approx(0.25 * 0.8 + 0.75 * (0.8 + 0.6 + 0.6) / 4)
    assert result[1].score == pytest.approx(0.25 * 0.9 + 0.75 * 0.9 / 4)
    assert consensus([[], []]) == []


def test_no_chain_or_multiple_votes_per_view():
    a, b, c = [
        Crown(box(x, 0, x + 10, 10), s) for x, s in [(0, 0.9), (3, 0.8), (6, 0.7)]
    ]
    assert len(consensus([[a], [b], [c]])) == 2
    assert len(consensus([[a, b], [b]])) == 2


def test_mask_crop_keeps_coordinates():
    masks = np.zeros((2, 20, 30), dtype=np.uint8)
    masks[1, 3:9, 7:22] = 1
    result = MagicMock()
    result.boxes.__len__.return_value = 2
    result.boxes.conf.tolist.return_value = [0.99, 0.72]
    result.masks.data = [MagicMock(), MagicMock()]
    for i, data in enumerate(result.masks.data):
        data.cpu.return_value.numpy.return_value = masks[i]
    found = list(model_instances(result, (60, 10, 120, 50), 120, 100, "segment", 10))
    assert len(found) == 1 and found[0].geom.bounds == (74, 16, 104, 28)
    assert found[0].score == 0.72


def test_tta_runs_four_views_returns_one_instance(tmp_path):
    path = tmp_path / "frame.png"
    im = Image.new("RGB", (50, 40))
    im.putpixel((0, 0), (255, 0, 0))
    im.save(path)
    model = MagicMock()

    def detect(source, **kwargs):
        result = MagicMock()
        result.boxes.__len__.return_value = 1
        result.boxes.conf.tolist.return_value = [0.8]
        result.boxes.xyxy.tolist.return_value = [
            [2, 4, 15, 25] if source.getpixel((0, 0))[0] else [35, 4, 48, 25]
        ]
        return [result]

    model.predict.side_effect = detect
    with Photo(path) as photo:
        trees = infer(
            photo, model, 0, task="detect", device="cpu", tile=0, tta=True, imgsz=384
        )
    assert [r.kwargs["imgsz"] for r in model.predict.call_args_list] == [
        384,
        384,
        512,
        512,
    ]
    assert len(trees) == 1 and trees[0].geom.bounds == (2, 4, 15, 25)
    assert trees[0].score == pytest.approx(0.8)


@pytest.mark.parametrize(
    "name,flags,expected",
    [
        (NEON, [], (400, NEON_SIZE, NEON_CONF, NEON_TTA)),
        (NEON21, [], (400, 640, 0.2, False)),
        (NEON, ["--no-tta", "--imgsz", "640", "--conf", ".2"], (400, 640, 0.2, False)),
        ("best.pt", ["--tta"], (1280, 1024, 0.3, True)),
    ],
)
def test_version_profiles(monkeypatch, name, flags, expected):
    parser = argparse.ArgumentParser()
    predict.options(parser)
    monkeypatch.setattr(predict, "device", lambda x: "cpu")
    cfg = predict.inference_args(parser.parse_args(["--weights", name, *flags]))
    assert tuple(cfg[k] for k in ("tile", "imgsz", "conf", "tta")) == expected


def test_calibration_uses_unique_matches_and_handles_unattainable_targets():
    metrics = Metrics()
    a, b = box(0, 0, 10, 10), box(22, 22, 32, 32)
    metrics.add([a, b], [(a, 0.8), (a, 0.75)], [], 0.8)
    row = neon_eval.calibration(metrics)
    assert row["precision_at_recall_90"] is None
    assert row["floor"]["predictions"] == 2 and row["floor"]["matched"] == 1
    assert row["best_f1"]["precision"] == 1
    other = Metrics()
    other.add([b], [], [], 0.5)
    assert neon_eval.calibration(other)["best_f1"] is None
    other.add([a] * 10, [(a, 0.1)] * 10, [], 0.5)
    assert neon_eval.calibration(other)["precision_at_recall_90"]["matched"] == 10
