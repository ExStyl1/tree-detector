"""Загрузка официальных весов Open Images V7 при первом запуске."""

from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

NAME = "yolov8m-oiv7.pt"
URL = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{NAME}"
SHA256 = "21ffa3718c577ac23e708e4c0544c49a20682efa03914d5f816166b54e8fd3fe"
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "models" / NAME


def _verify(path: Path) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(
                f"Контрольная сумма весов не совпала. Загрузите {NAME} заново."
            )


def get_weights(path: str | Path | None = None) -> Path:
    """Проверить стандартные веса или использовать указанный локальный файл."""
    if path is not None:
        custom = Path(path).expanduser().resolve()
        if not custom.is_file() or custom.suffix.lower() != ".pt":
            raise ValueError(f"Укажите существующий файл весов .pt: {custom}")
        if custom != DEFAULT_WEIGHTS:
            return custom

    if DEFAULT_WEIGHTS.is_file():
        _verify(DEFAULT_WEIGHTS)
        return DEFAULT_WEIGHTS

    folder = DEFAULT_WEIGHTS.parent
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with requests.get(URL, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        _verify(partial)
        partial.replace(DEFAULT_WEIGHTS)
    except requests.RequestException as exc:
        raise OSError(f"Не удалось скачать веса. Скачайте {URL} в {folder}.") from exc
    finally:
        partial.unlink(missing_ok=True)
    return DEFAULT_WEIGHTS
