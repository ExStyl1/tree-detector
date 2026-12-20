"""Read-only Windows preflight. The optional CSV is created exclusively."""

import argparse
import csv
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.data import inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--weights", nargs="*", type=Path, default=[])
    a = p.parse_args()
    if a.manifest and not a.source:
        p.error("--manifest требует --source")
    print(platform.platform(), platform.python_version())
    for pkg in [
        "torch",
        "torchvision",
        "ultralytics",
        "numpy",
        "opencv-python",
        "shapely",
        "rasterio",
        "streamlit",
    ]:
        try:
            print(pkg, version(pkg))
        except PackageNotFoundError:
            print(pkg, "отсутствует")
    try:
        import torch
        import torchvision

        use_cuda = torch.cuda.is_available()
        print("CUDA build:", torch.version.cuda, "available:", use_cuda)
        if use_cuda:
            print(
                torch.cuda.get_device_name(0),
                torch.cuda.get_device_capability(0),
                round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
                "GiB",
            )
        d = "cuda" if use_cuda else "cpu"
        x = torch.ones((16, 16), device=d)
        assert (x @ x)[0, 0].item() == 16
        torchvision.ops.nms(
            torch.tensor([[0.0, 0.0, 2.0, 2.0]], device=d), x[0, :1], 0.5
        )
        print("MatMul + torchvision NMS OK:", d)
    except (RuntimeError, ImportError, OSError, AssertionError, AttributeError) as exc:
        print("ОШИБКА среды:", exc)
    for path in a.weights:
        print(path, f"{path.stat().st_size:,} bytes" if path.is_file() else "не найден")
    if not a.source:
        return
    rows = inventory(a.source)
    print(f"Снимков: {len(rows)}. Рамок: {sum(len(r['boxes']) for r in rows)}.")
    if a.manifest:
        a.manifest.parent.mkdir(parents=True, exist_ok=True)
        with a.manifest.open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=["image", "source", "area", "split", "v8_seen"]
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({"image": row["image"], "v8_seen": "unknown"})
        print("Заполните source, area, split и v8_seen в", a.manifest)


if __name__ == "__main__":
    main()
