import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import neon_eval
import predict
from download_models import AERIAL_SIZE, NEON, NEON_SIZE
from src.common import read_json


def test_index_has_independent_sites():
    rows = read_json(neon_eval.INDEX)["images"]
    train = read_json(Path(__file__).parents[1] / "docs/neon/samples.json")["train"]
    train_sites = {r["site"] for r in train}
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(train) == 65 and len(val) == 8 and len(test) == 7
    assert sum(len(r["boxes"]) for r in test) == 334
    assert sum(len(r["boxes"]) for r in val) == 295
    assert sum(r["masks"] for r in train) == 1925
    assert not train_sites.intersection(r["site"] for r in rows)
    assert not {r["site"] for r in val}.intersection(r["site"] for r in test)
    assert len({r["sha256"] for r in rows}) == len(rows)


def test_range_download_checks_digest_and_reuses_local_files(tmp_path, monkeypatch):
    archive = io.BytesIO()
    payload = b"test RGB"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as f:
        f.writestr("evaluation/RGB/scene.tif", payload)
        size = f.getinfo("evaluation/RGB/scene.tif").compress_size
    row = {
        "file": "scene.tif",
        "offset": 20,
        "compressed_size": size,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    get = MagicMock()
    response = get.return_value.__enter__.return_value
    response.status_code = 206
    response.raw.read.return_value = archive.getvalue().ljust(size + 600, b"\0")
    monkeypatch.setattr(neon_eval.requests, "get", get)
    neon_eval.prepare([row], tmp_path, True)
    neon_eval.prepare([row], tmp_path, True)
    assert get.call_count == 1
    assert get.call_args.kwargs["headers"]["Range"] == f"bytes=20-{19 + size + 600}"
    assert (tmp_path / "scene.tif").read_bytes() == payload
    with pytest.raises(ValueError, match="SHA-256"):
        neon_eval.fetch_tile({**row, "sha256": "bad"})
    response.status_code = 200
    with pytest.raises(ValueError, match="Range"):
        neon_eval.fetch_tile(row)
    (tmp_path / "scene.tif").write_bytes(b"other")
    with pytest.raises(ValueError, match="без изменений"):
        neon_eval.prepare([row], tmp_path, True)
    assert (tmp_path / "scene.tif").read_bytes() == b"other"


@pytest.mark.parametrize(
    "args,tile,imgsz",
    [
        ([], 512, AERIAL_SIZE),
        (["--weights", NEON], 400, NEON_SIZE),
        (["--weights", "custom.pt"], 1280, 1024),
        (["--weights", NEON, "--tile", "0", "--imgsz", "512"], 0, 512),
    ],
)
def test_model_defaults(monkeypatch, args, tile, imgsz):
    p = argparse.ArgumentParser()
    predict.options(p, require_weights=False)
    monkeypatch.setattr(predict, "device", lambda _: "cpu")
    opts = predict.inference_args(p.parse_args(args))
    assert (opts["tile"], opts["imgsz"]) == (tile, imgsz)


def test_detect_on_lzw_tiff_skips_fake_masks(tmp_path):
    from PIL import Image
    from shapely.geometry import box

    from src.inference import Photo
    from tiling import Crown
    from visualize import save_detections

    source = tmp_path / "original.tif"
    Image.new("RGB", (160, 150), "#10203a").save(source, compression="tiff_lzw")
    before = source.read_bytes()
    out = tmp_path / "result"
    with Photo(source) as photo:
        save_detections(out, photo, [Crown(box(10, 11, 95, 98), 0.75)], source, {})
    result = read_json(out / "results.json")
    assert result["tree_count"] == 1 and result["task"] == "detect"
    assert result["trees"] == [{"id": 1, "bbox": [10, 11, 95, 98], "confidence": 0.75}]
    assert (out / "result.jpg").is_file() and not (out / "masks").exists()
    assert source.read_bytes() == before
