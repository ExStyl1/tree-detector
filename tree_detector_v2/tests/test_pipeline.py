import csv

import numpy as np
import pytest
from PIL import Image
from shapely import Point
from shapely.geometry import box

from evaluate import Metrics, average_precision, pair_ids
from prepare_dataset import export
from src.common import fresh, read_json, write_json
from src.data import parse_text, validate_polygons, verified, with_groups
from src.inference import Photo
from tiling import Crown, deduplicate, windows
from visualize import save_result


@pytest.mark.parametrize("size", [(120, 80), (1280, 1280), (3000, 2000), (512, 2049)])
def test_tiling_covers_all(size):
    w, h = size
    seen = np.zeros((h, w), bool)
    rects = list(windows(w, h, 1024, 0.25))
    for x, y, r, b in rects:
        assert 0 <= x < r <= w and 0 <= y < b <= h
        seen[y:b, x:r] = True
    assert seen.all() and len(set(rects)) == len(rects)


def test_border_duplicate_keeps_complete():
    a = Crown(Point(87, 50).buffer(16), 0.74, (50, 0, 150, 100))
    b = Crown(a.geom.intersection(box(0, 0, 90, 100)), 0.94, (0, 0, 90, 100), True)
    assert deduplicate([b, a]) == [a]


def test_fragment_union():
    a = Crown(box(50, 0, 100, 40), 0.9, (0, 0, 100, 100), True)
    b = Crown(box(80, 0, 130, 40), 0.8, (80, 0, 180, 100), True)
    merged = deduplicate([a, b])
    assert len(merged) == 1 and merged[0].geom.area == 3200


def test_same_box_distinct_crowns():
    from shapely.geometry import Polygon

    a = Crown(Polygon([(0, 0), (50, 0), (0, 50)]), 0.96, (0, 0, 100, 100))
    b = Crown(Polygon([(0, 50), (50, 0), (50, 50)]), 0.96, (0, 0, 100, 100))
    assert len(deduplicate([a, b])) == 2


def test_weak_whole_cannot_suppress_operating_prediction():
    a = Crown(box(60, 10, 101, 60), 0.01, (0, 0, 130, 100))
    b = Crown(box(60, 10, 98, 60), 0.84, (0, 0, 98, 100), True)
    assert deduplicate([a, b], priority_conf=0.35)[0] == b


def test_metrics_one_to_one_and_neighbours():
    truth = [Point(15, 10).buffer(10), Point(35, 10).buffer(10)]
    pairs = pair_ids(truth, 2)
    assert pairs == [(0, 1)]
    metric = Metrics()
    metric.add(truth, [(truth[0], 0.99), (truth[0], 0.9), (truth[1], 0.8)], pairs, 0.35)
    result = metric.report()
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1 and result["separated_fraction"] == 1
    assert result["mean_Dice_matched"] == pytest.approx(1)
    assert 0.8 < result["mAP50_95"] < 0.9
    missed = Metrics()
    missed.add(truth, [(truth[0], 0.9)], pairs, 0.35)
    assert missed.report()["IoU_per_GT"] == pytest.approx(0.5)
    assert missed.report()["separated_fraction"] == 0
    assert average_precision([], 2) == 0 and average_precision([], 0) is None


@pytest.mark.parametrize(
    "poly",
    [
        [[1, 1], [12, 1], [12, 8], [1, 8]],
        [[1, 1], [12, 9], [12, 1], [1, 9]],
        [[-1, 1], [9, 1], [1, 9]],
        [[1, 1], [1, 3], [2, 1]],
    ],
)
def test_bad_polygons(poly):
    with pytest.raises(ValueError):
        validate_polygons([poly], 32, 32)


def make_data(folder):
    root = folder / "data"
    path = folder / "groups.csv"
    for sub in ["images", "labels"]:
        (root / sub).mkdir(parents=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "source", "area", "split", "v8_seen"])
        for i, split in enumerate(["train", "val", "test"]):
            Image.new("RGB", (40, 40), (80, i, 0)).save(root / "images" / f"{i}.png")
            (root / "labels" / f"{i}.txt").write_text("0 0.5 0.5 0.5 0.5")
            writer.writerow([f"images/{i}.png", "urban", f"site{i}", split, "no"])
    return root, path


def test_export_needs_review_and_preserves_original(tmp_path):
    root, csv_path = make_data(tmp_path)
    meta = with_groups(root, csv_path)
    drafts = tmp_path / "review"
    drafts.mkdir()
    write_json(drafts / "index.json", {"root": str(root), "rows": meta})
    out = tmp_path / "ready"

    def fill(status):
        for row in meta:
            write_json(
                drafts / (row["id"] + ".json"),
                {
                    "status": status,
                    "polygons": [[[10, 10], [29, 13], [24, 27], [13, 30]]],
                },
            )

    fill("draft")
    with pytest.raises(ValueError):
        export(drafts, out)
    fill("approved")
    export(drafts, out)
    assert len(verified(out)) == 3
    label = next((out / "labels/train").glob("*.txt"))
    assert len(parse_text(label, True)[0]) == 4
    assert (root / "labels/0.txt").read_text() == "0 0.5 0.5 0.5 0.5"
    with pytest.raises(FileExistsError):
        export(drafts, out)
    label.write_text("0 .5 .5 .2 .2")
    with pytest.raises(ValueError):
        verified(out)


def test_split_leak(tmp_path):
    root, csv_path = make_data(tmp_path)
    csv_path.write_text(csv_path.read_text().replace("site1", "site0"))
    with pytest.raises(ValueError, match="Участок"):
        with_groups(root, csv_path)


def test_duplicate_input(tmp_path):
    root, csv_path = make_data(tmp_path)
    (root / "images/2.png").write_bytes((root / "images/1.png").read_bytes())
    with pytest.raises(ValueError, match="Дубли"):
        with_groups(root, csv_path)


def test_box_is_not_segment(tmp_path):
    root, _ = make_data(tmp_path)
    with pytest.raises(ValueError):
        parse_text(root / "labels/0.txt", True)


def test_geotiff_16bit_and_exports(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    path = tmp_path / "geo.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=150,
        height=110,
        count=3,
        transform=from_origin(30, 60, 0.001, 0.001),
        crs="EPSG:4326",
        dtype="uint16",
    ) as ds:
        ds.write(np.arange(3 * 110 * 150, dtype="uint16").reshape(3, 110, 150))
    out = tmp_path / "output"
    with Photo(path) as photo:
        assert photo.read((40, 40, 60, 80)).size == (20, 40)
        save_result(out, photo, [Crown(box(7, 12, 45, 54), 0.8)], path, {})
    result = read_json(out / "results.json")
    assert result["tree_count"] == 1
    assert result["trees"][0]["area_px"] == 38 * 42
    with Image.open(out / "masks/000001.png") as crop:
        assert crop.size == (38, 42)
    assert len(read_json(out / "trees.geojson")["features"]) == 1


def test_unique_run_directory(tmp_path):
    assert fresh(tmp_path, "train") != fresh(tmp_path, "train")


def test_split_planner_areas_are_global_and_v8_separate():
    from split_groups import propose

    rows = [
        {
            "image": str(i),
            "source": str(i % 2),
            "area": str(i // 2),
            "v8_seen": "no" if i < 4 else "yes",
            "split": "",
        }
        for i in range(24)
    ]
    propose(rows)
    assert {r["split"] for r in rows} == {"test", "train", "val"}
    assert all(r["v8_seen"] == "no" for r in rows if r["split"] == "test")
    assert all(rows[i]["split"] == rows[i + 1]["split"] for i in range(0, 24, 2))


def test_many_tile_border_multiplicity():
    poly = Point(101, 101).buffer(21)
    rects = [(0, 0, 120, 120), (80, 0, 200, 120), (0, 80, 120, 200), (80, 80, 200, 200)]
    items = [Crown(poly.intersection(box(*r)), 0.92, r, True) for r in rects]
    result = deduplicate(items)
    assert len(result) == 1
    assert result[0].geom.area == pytest.approx(poly.area, rel=0.001)
