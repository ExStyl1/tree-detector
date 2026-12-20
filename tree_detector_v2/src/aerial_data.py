"""Pinned assets for aerial training and evaluation. Existing files stay intact."""

import shutil
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from download_models import RELEASES
from src.common import digest, read_json

REPORTS = Path(__file__).resolve().parents[1] / "docs" / "aerial23"
MANIFEST = REPORTS / "samples.json"
RELEASE = RELEASES + "/v2.3.0"
ARCHIVES = {
    "eval": "ac76008ecf7d83b62aafacae4313d10593f1057b3708c08b858af05de15bbaf5",
    "train": "9d5aa6c9258e06a1061b8de53226d988c57fed9f51cb578df222dea3257f314a",
}
BAM_URL = (
    "https://huggingface.co/datasets/CanopyRS/BAMForests/resolve/"
    "8395a62de9cdb05c43606d70405d423c64d70e46/data/train-00000-of-00039.parquet"
)
BAM_SHA = "50b87d8d7dd7581f2e2869ba528bf033332f281dfdd74c79c0ad9ec56a0d4551"


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Ошибка SHA-256 у {path}. Используйте другую папку.")


def fetch(path, url, sha, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Нет {path}. Для загрузки добавьте --download.")
        print("Загрузка", path.name, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
            tmp = Path(fp.name)
        try:
            with requests.get(url, timeout=(20, 120), stream=True) as res:
                res.raise_for_status()
                with tmp.open("wb") as out:
                    for block in res.iter_content(2**20):
                        out.write(block)
            checked(tmp, sha)
            path.hardlink_to(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    checked(path, sha)
    return path


def files(row):
    key, group = row["key"], row["group"]
    yield f"images/{group}/{key}.png", row["image_sha256"]
    if "label_sha256" in row:
        yield f"labels/{group}/{key}.txt", row["label_sha256"]
    if "calibration_sha256" in row:
        yield f"calibration/{key}.png", row["calibration_sha256"]


def unpack(archive, root, rows):
    """Only extract named files, and verify each before making it visible."""
    with zipfile.ZipFile(archive) as z:
        for row in rows:
            for member, sha in files(row):
                path = root / member
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError(member)
                if not path.exists():
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
                        tmp = Path(fp.name)
                    try:
                        with z.open(member) as src, tmp.open("wb") as out:
                            shutil.copyfileobj(src, out)
                        checked(tmp, sha)
                        path.hardlink_to(tmp)
                    finally:
                        tmp.unlink(missing_ok=True)
                checked(path, sha)


def prepare(root, split, download):
    rows = [r for r in read_json(MANIFEST) if r["group"] == split]
    if not rows:
        raise ValueError(split)
    group = "train" if split == "train" else "eval"
    name = f"aerial23-{group}.zip"
    archive = fetch(root / name, RELEASE + "/" + name, ARCHIVES[group], download)
    unpack(archive, root, [r for r in rows if r["dataset"] != "BAMForests"])
    return rows
