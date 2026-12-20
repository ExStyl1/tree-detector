import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon, box

import aerial_eval as aerial
import predict
from download_models import AERIAL, AERIAL_CONF, AERIAL_SIZE, AERIAL_TTA
from src.aerial_data import MANIFEST, fetch, unpack
from src.common import read_json
from src.inference import Photo, infer
from tiling import Crown
from train_aerial import bam_polygons


def test_training_and_evaluation_sources_are_disjoint():
    rows = read_json(MANIFEST)
    assert len(rows) == len({r["image_sha256"] for r in rows}) == 315
    assert len({r["key"] for r in rows}) == len(rows)
    split = {g: [r for r in rows if r["group"] == g] for g in ["train", "val", "test"]}
    assert [(len(rs), sum(r["n"] for r in rs)) for rs in split.values()] == [
        (270, 9627),
        (13, 505),
        (32, 1240),
    ]
    assert sum(r["n"] for r in split["train"] if r["dataset"] != "NEON") == 4621
    columns = {
        g: {int(r["key"].split("_")[1]) for r in rs if r["dataset"] == "halle"}
        for g, rs in split.items()
    }
    assert max(columns["train"]) <= 10
    assert columns["val"] == {12, 13}
    assert columns["test"] == {18, 19}
    test_sites = {
        r["tile"].split("_")[0] for r in split["test"] if r["dataset"] == "NEON"
    }
    assert test_sites.isdisjoint(
        r["key"].split("_")[0]
        for r in split["train"] + split["val"]
        if r["dataset"] == "NEON"
    )
    for r in rows:
        if r["dataset"] in ("QuebecTrees", "BAMForests"):
            assert r["group"] == "train"
        if r["dataset"] == "NEON" and r["group"] == "test":
            assert "label_sha256" not in r


def test_ninety_ninety_requires_the_same_cutoff():
    # Selective and permissive modes each meet only one objective.
    records = [(0.8, True)] * 10 + [(0.3, False)] * 40 + [(0.1, True)] * 90
    result = aerial.choose_threshold(records, 100)
    assert result["strict"]["precision"] == 1
    assert result["strict"]["recall"] == 0.1
    assert not result["selected"]["meets_target"]
    assert aerial.operating_point(90, 100, 100)["meets_target"]
    assert not aerial.operating_point(89, 90, 100)["meets_target"]
    assert not aerial.operating_point(90, 101, 100)["meets_target"]
    with pytest.raises(ValueError):
        aerial.choose_threshold([], 100)


def test_test_cannot_tune_weights(tmp_path):
    with pytest.raises(ValueError, match="валидация"):
        aerial.evaluate(
            tmp_path, [{"group": "test"}], None, 384, True, "cpu", 0.2, True
        )


def test_mask_score_excludes_box_only_neon():
    g = box(0, 0, 10, 10)
    small = Polygon([(0, 0), (10, 0), (3, 2), (0, 10)])
    rows = [
        ({"dataset": "NEON", "key": "a"}, [g], [Crown(g, 0.8)]),
        ({"dataset": "halle", "key": "b"}, [g], [Crown(small, 0.7), Crown(g, 0.01)]),
    ]
    report, _ = aerial.score_rows(rows, 0.4)
    assert report["combined_box"]["matched"] == 2
    assert report["halle_mask"]["gt"] == 1
    assert report["halle_mask"]["matched"] == 0
    assert report["combined_box"]["mae"] == 0


def test_only_listed_and_verified_files_are_extracted(tmp_path):
    payload = b"checked"
    row = {
        "key": "image",
        "group": "test",
        "image_sha256": hashlib.sha256(payload).hexdigest(),
    }
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as z:
        z.writestr("images/test/image.png", payload)
        z.writestr("../not-listed", b"ignored")
    dest = tmp_path / "root"
    unpack(bundle, dest, [row])
    path = dest / "images/test/image.png"
    assert path.read_bytes() == payload and not (tmp_path / "not-listed").exists()
    path.write_bytes(b"local")
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(bundle, dest, [row])
    assert path.read_bytes() == b"local"
    with pytest.raises(FileNotFoundError):
        fetch(tmp_path / "none", None, None, False)


def test_eight_views_map_back_to_one_original_mask(tmp_path):
    source = tmp_path / "tile.png"
    im = np.zeros((40, 60, 3), dtype="uint8")
    im[6:17, 3:28] = 255
    Image.fromarray(im).save(source)
    model = MagicMock()

    def predict_view(source, **kw):
        mask = (np.asarray(source)[:, :, 0] > 0).astype("uint8")
        result = MagicMock()
        result.boxes.__len__.return_value = 1
        result.boxes.conf.tolist.return_value = [0.9]
        data = MagicMock()
        data.cpu.return_value.numpy.return_value = mask
        result.masks.data = [data]
        return [result]

    model.predict.side_effect = predict_view
    with Photo(source) as photo:
        items = infer(photo, model, 0, device="cpu", imgsz=384, tile=0, tta="eight")
    assert model.predict.call_count == 8
    assert len(items) == 1 and items[0].geom.bounds == (3, 6, 28, 17)
    assert items[0].score == pytest.approx(0.9)
    assert (
        len({c.kwargs["source"].tobytes() for c in model.predict.call_args_list}) == 4
    )


@pytest.mark.parametrize(
    "flags,mode",
    [([], AERIAL_TTA), (["--tta8"], "eight"), (["--no-tta"], False), (["--tta"], True)],
)
def test_aerial_profile(monkeypatch, flags, mode):
    p = argparse.ArgumentParser()
    predict.options(p, require_weights=False)
    monkeypatch.setattr(predict, "device", lambda _: "cpu")
    args = p.parse_args(flags)
    assert args.weights == Path("models") / AERIAL
    kw = predict.inference_args(args)
    assert (kw["tile"], kw["imgsz"], kw["conf"], kw["tta"]) == (
        512,
        AERIAL_SIZE,
        AERIAL_CONF,
        mode,
    )


def test_bam_rejects_trees_in_groups_and_retains_polygon():
    g = {"segmentation": [[[0, 0, 90, 10, 50, 76, 0, 32]]], "iscrowd": [False]}
    assert len(bam_polygons(g, 100)) == 1
    with pytest.raises(ValueError, match="отдельных"):
        bam_polygons({**g, "iscrowd": [True]}, 100)


def test_published_protocol():
    from download_models import ASSETS, NEON
    from src.aerial_data import REPORTS
    from src.common import digest

    reference = read_json(REPORTS / "baseline.json")
    val = read_json(REPORTS / "val.json")
    current = read_json(REPORTS / "test.json")
    selection = read_json(REPORTS / "selection.json")
    assert selection["selected"] == val["settings"] == current["settings"]
    assert selection["selected"]["conf"] == AERIAL_CONF
    assert selection["selected"]["tta"] == AERIAL_TTA
    assert val["combined_box"]["gt"] == 505
    previous = read_json(REPORTS / "previous_settings.json")
    assert previous["settings"] == reference["settings"]
    for result in [current, reference, previous, read_json(REPORTS / "strict.json")]:
        model = NEON if result is reference else AERIAL
        assert ASSETS[model][1] == result["weights_sha256"]
        assert result["manifest_sha256"] == digest(MANIFEST)
        assert [(r["id"], r["gt"]) for r in result["images"]] == [
            (r["id"], r["gt"]) for r in reference["images"]
        ]
        assert result["halle_mask"]["gt"] == 305
        b = result["combined_box"]
        assert b["gt"] == 1240 and len(result["images"]) == 32
        assert b["matched"] == sum(r["matched"] for r in result["images"])
        assert b["predictions"] == sum(r["predictions"] for r in result["images"])
        assert b["recall"] == pytest.approx(b["matched"] / 1240)
        assert b["precision"] == pytest.approx(b["matched"] / b["predictions"])
        assert b["meets_target"] == (min(b["recall"], b["precision"]) >= 0.90)
