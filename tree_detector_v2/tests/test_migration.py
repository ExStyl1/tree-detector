from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import migrate_v8
from prepare_dataset import export
from src.common import read_json, write_json


def test_candidates_keep_original_boxes_and_prefer_best_score(monkeypatch, tmp_path):
    original = [[0, 0, 0.5, 0.5]]
    separate = [0.6, 0.6, 0.9, 0.9]

    def predict(**kwargs):
        assert kwargs["classes"] == [553]
        assert kwargs["conf"] == 0.67
        assert kwargs["imgsz"] == 1024
        assert not kwargs["save"]
        boxes = SimpleNamespace(
            conf=np.array([0.71, 0.92, 0.85, 0.79, 0.90]),
            xyxyn=np.array(
                [
                    separate,
                    [0.1, 0.1, 0.4, 0.4],  # fragment of a labelled tree
                    [0.05, 0.05, 0.55, 0.55],
                    [0, 0, 0, 0],  # degenerate box
                    separate,
                ]
            ),
        )
        return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setattr(
        migrate_v8, "load_model", lambda *args: (SimpleNamespace(predict=predict), 553)
    )
    monkeypatch.setattr(migrate_v8, "device", lambda _: "cpu")
    weights = tmp_path / "test.pt"
    weights.write_bytes(b"test")
    teacher = migrate_v8.DetectorHints(
        SimpleNamespace(v8=weights, sam=weights, device="cpu", imgsz=1024, conf=0.67)
    )
    assert teacher.suggest(None, original) == [{"box": separate, "confidence": 0.90}]
    assert original == [[0, 0, 0.5, 0.5]]


def test_only_train_gets_hints_and_drafts_are_protected(monkeypatch, tmp_path):
    source = tmp_path / "data"
    project = tmp_path / "review"
    manifest = tmp_path / "groups.csv"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    records = ["image,source,area,split,v8_seen"]
    for i, split in enumerate(["test", "val", "train"], 1):
        Image.new("RGB", (32, 32), (i, 0, 0)).save(source / "images" / f"{i}.png")
        (source / "labels" / f"{i}.txt").write_text("")
        records.append(f"images/{i}.png,demo,{i},{split},no")
    manifest.write_text("\n".join(records), encoding="utf-8")
    weights = tmp_path / "test.pt"
    weights.write_bytes(b"test")
    seen = []

    def predict(**kwargs):
        seen.append(kwargs["source"].getpixel((0, 0))[0])
        boxes = SimpleNamespace(
            conf=np.array([0.9]), xyxyn=np.array([[0.1, 0.1, 0.9, 0.9]])
        )
        return [SimpleNamespace(boxes=boxes)]

    def masks(model, image, prompts, backend, batch):
        assert prompts == [[0.1, 0.1, 0.9, 0.9]]
        return [[[5, 5], [20, 7], [12, 24]]], []

    import sys

    import generate_masks

    monkeypatch.setattr(
        migrate_v8, "load_model", lambda *args: (SimpleNamespace(predict=predict), 0)
    )
    monkeypatch.setattr(migrate_v8, "device", lambda _: "cpu")
    monkeypatch.setattr(generate_masks, "device", lambda _: "cpu")
    monkeypatch.setattr(generate_masks, "propose", masks)
    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(SAM=lambda _: object())
    )
    args = [
        "--source",
        str(source),
        "--manifest",
        str(manifest),
        "--project",
        str(project),
        "--sam",
        str(weights),
        "--v8",
        str(weights),
    ]
    migrate_v8.main(args + ["--limit", "1"])
    index = read_json(project / "index.json")
    train, *held_out = index["rows"]
    assert train["split"] == "train" and not train["boxes"]
    path = project / (train["id"] + ".json")
    draft = read_json(path)
    assert draft["status"] == "draft" and len(draft["suggestions"]) == 1
    with pytest.raises(ValueError, match="Проверьте все снимки"):
        export(project, tmp_path / "export")
    draft.update(status="approved", polygons=[[[5, 5], [22, 9], [12, 24]]])
    write_json(path, draft)
    migrate_v8.main(args)
    assert seen == [3]
    assert read_json(path) == draft
    assert all(
        not read_json(project / (row["id"] + ".json"))["suggestions"]
        for row in held_out
    )
    assert all(not p.read_bytes() for p in (source / "labels").glob("*.txt"))
    with pytest.raises(SystemExit):
        migrate_v8.main(args + ["--conf", "0.8"])
    weights.write_bytes(b"changed model")
    with pytest.raises(SystemExit):
        migrate_v8.main(args)
    assert read_json(path) == draft


@pytest.mark.parametrize("option,value", [("--conf", "1"), ("--imgsz", "0")])
def test_invalid_migration_params(option, value, capsys):
    with pytest.raises(SystemExit):
        migrate_v8.main(
            [
                "--source",
                "a",
                "--manifest",
                "b",
                "--project",
                "c",
                "--v8",
                "d",
                option,
                value,
            ]
        )
    assert "0 < conf < 1" in capsys.readouterr().err
