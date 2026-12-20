"""Train one or more independent YOLO26m-seg experiments."""

import argparse
import csv
import json
from pathlib import Path

import yaml

from src.common import device, digest, fresh, load_model, write_json
from src.data import verified


def run(a):
    import torch
    import ultralytics

    data = a.data.resolve()
    verified(data)
    expected = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "tree"},
    }
    if yaml.safe_load((data / "data.yaml").read_text("utf-8")) != expected:
        raise ValueError("Проверьте неизменность data.yaml из prepare_dataset.py")
    backend = device(a.device)
    if backend == "cpu" and not a.allow_cpu:
        raise ValueError("Нет CUDA. Укажите --allow-cpu для локальной проверки.")
    if backend == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS недоступен")
    use_amp = (
        isinstance(backend, int)
        and torch.cuda.get_device_capability(backend)[0] >= 7
        and not a.no_amp
    )
    configs = [{"name": a.name, "batch": a.batch, "imgsz": a.imgsz}]
    if a.compare:
        configs = yaml.safe_load(a.compare.read_text("utf-8"))["experiments"]
    if not configs or len({cfg["name"] for cfg in configs}) != len(configs):
        raise ValueError("Имена экспериментов должны быть уникальными")
    group = fresh(a.output, "training")
    print("Эксперимент:", group)
    summary = []
    for cfg in configs:
        if (
            set(cfg) != {"name", "batch", "imgsz"}
            or cfg["batch"] < 1
            or cfg["imgsz"] < 32
            or cfg["imgsz"] % 32
        ):
            raise ValueError("Укажите name, batch >= 1 и imgsz кратный 32")
        tag = cfg["name"]
        if not tag or Path(tag).name != tag or tag in {".", ".."}:
            raise ValueError(tag)
        model, _ = load_model(a.weights, "segment", require_tree=a.finetune)
        if (
            model.model.model[-1].__class__.__name__ != "Segment26"
            or model.model.yaml.get("scale") != "m"
        ):
            raise ValueError("Нужны именно сегментационные веса YOLO26m-seg")
        settings = dict(
            data=str(data / "data.yaml"),
            project=str(group),
            epochs=a.epochs,
            device=backend,
            workers=a.workers,
            seed=a.seed,
            patience=a.patience,
            plots=True,
            save=True,
            amp=use_amp,
            exist_ok=False,
            overlap_mask=False,
            **cfg,
        )
        info = {
            "settings": settings,
            "mode": "finetune" if a.finetune else "base",
            "model": str(a.weights),
            "sha256": digest(a.weights),
            "manifest_sha": digest(data / "manifest.json"),
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        }
        write_json(group / (tag + ".json"), info)
        model.train(**settings)
        dest = Path(model.trainer.save_dir)
        for weights in ("best.pt", "last.pt"):
            if not (dest / "weights" / weights).is_file():
                raise FileNotFoundError(weights)
        with (dest / "results.csv").open(encoding="utf-8") as f:
            rows = [
                {
                    k.strip(): float(v)
                    for k, v in r.items()
                    if k.strip().startswith("metrics/") or k.strip() == "epoch"
                }
                for r in csv.DictReader(f)
            ]
        best = max(rows, key=lambda r: r.get("metrics/mAP50-95(M)", -1))
        summary.append(
            {
                "path": str(dest),
                "best_mask_epoch": best,
                "amp_actual": bool(model.trainer.amp),
            }
        )
        write_json(group / "comparison.json", summary)
        print(json.dumps(summary[-1], ensure_ascii=False))
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, required=True, help="Каталог проверенного набора"
    )
    p.add_argument("--weights", type=Path, default=Path("models/yolo26m-seg.pt"))
    p.add_argument("--finetune", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--name", default="crowns")
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    for name, value in {
        "batch": 2,
        "imgsz": 768,
        "epochs": 80,
        "patience": 12,
        "seed": 42,
        "workers": 0,
    }.items():
        p.add_argument("--" + name, type=int, default=value)
    args = p.parse_args()
    if min(args.epochs, args.batch) < 1 or min(args.patience, args.workers) < 0:
        p.error("Проверьте epochs, batch, patience и workers")
    run(args)
