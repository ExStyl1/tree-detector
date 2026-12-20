"""Скачать выбранные веса с GitHub Releases и проверить SHA-256."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from src.common import digest

OFFICIAL = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
RELEASES = "https://github.com/ExStyl1/tree-detector/releases/download"
SAM = "sam2.1_t.pt"
BASE = "yolo26m-seg.pt"
V8 = "trees-combined-v1-best.pt"
LAST = "trees-combined-v1-last.pt"
NEON21 = "yolo26m-seg-neon.pt"
NEON = "yolo26m-seg-neon-v2.pt"
NEON_SIZE = 384
NEON_CONF = 0.15
NEON_TTA = True
AERIAL = "yolo26m-seg-aerial-v23.pt"
AERIAL_SIZE = 384
AERIAL_CONF = 0.18
AERIAL_TTA = True
AERIAL_STRICT = 0.48


def profile(filename):
    """Default input size, cutoff and multi-view inference for published files."""
    if filename == AERIAL:
        return AERIAL_SIZE, AERIAL_CONF, AERIAL_TTA
    if filename == NEON:
        return NEON_SIZE, NEON_CONF, NEON_TTA
    if filename == NEON21:
        return 640, 0.20, False
    return (640 if filename in (V8, LAST) else 1024), 0.30, False


ASSETS = {
    SAM: (OFFICIAL, "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3"),
    BASE: (
        OFFICIAL,
        "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
    ),
    V8: (
        f"{RELEASES}/trees-combined-v1",
        "616e802d86625c5ef07aef8146d0410c9e1bf85b7c28908b2143b6d8239363b5",
    ),
    LAST: (
        f"{RELEASES}/trees-combined-v1",
        "029d406ba436822a5ac8d966fc0926081e1019fe10d39927eb9f3b4032e67e8c",
    ),
    AERIAL: (
        f"{RELEASES}/v2.3.0",
        "701bb0865944942fa793e0d523f32ad04aacb58088d80d8afa23a24e07299ad1",
    ),
    NEON: (
        f"{RELEASES}/v2.2.0",
        "4a716bc4fa36f78b84ac472979e291eaef9036e750871dc7fe19b23f368f0012",
    ),
    NEON21: (
        f"{RELEASES}/v2.1.0",
        "8fa3901316356b8ec434e9798b7f8b4d30741ae3e4981a93b7bab8bf7f7c45ef",
    ),
}
PRESETS = {
    "train": (SAM, BASE),
    "aerial": (AERIAL,),
    "neon": (NEON,),
    "neon21": (NEON21,),
    "v8": (V8,),
    "v8-last": (LAST,),
    "migration": (V8, SAM, BASE),
}


def download(folder, preset="train"):
    folder.mkdir(parents=True, exist_ok=True)
    for name in PRESETS[preset]:
        base, expected = ASSETS[name]
        path = folder / name
        if not path.exists():
            print("Загрузка", name, flush=True)
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                partial = Path(tmp.name)
            try:
                with requests.get(
                    f"{base}/{name}", stream=True, timeout=(15, 120)
                ) as response:
                    response.raise_for_status()
                    with partial.open("wb") as file:
                        for data in response.iter_content(2**20):
                            file.write(data)
                if digest(partial) != expected:
                    raise ValueError(f"Неверная сумма SHA-256 для {name}")
                path.hardlink_to(partial)
            finally:
                partial.unlink(missing_ok=True)
        if digest(path) != expected:
            raise ValueError(
                f"{path} отличается от файла релиза. Оставлен без изменений."
            )
        print("OK", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preset",
        choices=PRESETS,
        default="train",
        help="aerial — вид сверху 2.3, train — исходные SAM и YOLO26, neon — сегментация 2.2, neon21 — версия 2.1, "
        "v8 и v8-last — детекторы, migration — v8 и исходные веса",
    )
    p.add_argument("--dir", type=Path, default=Path("models"))
    args = p.parse_args()
    download(args.dir, args.preset)
