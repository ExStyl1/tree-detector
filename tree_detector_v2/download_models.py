"""Fetch only the two official starting checkpoints. Refuse to replace existing files."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from src.common import digest

ASSETS = {
    "sam2.1_t.pt": "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3",
    "yolo26m-seg.pt": "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
}


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in ASSETS.items():
        path = folder / name
        if not path.exists():
            url = (
                "https://github.com/ultralytics/assets/releases/download/v8.4.0/" + name
            )
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                partial = Path(tmp.name)
            try:
                with requests.get(url, stream=True, timeout=(15, 120)) as response:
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
                f"{path} отличается от официального файла. Оставлен без изменений."
            )
        print("OK", path)


if __name__ == "__main__":
    download(Path("models"))
