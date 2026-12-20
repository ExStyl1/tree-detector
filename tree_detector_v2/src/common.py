"""Utilities shared by data preparation, training and prediction."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def fresh(root, name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Недопустимое имя запуска")
    folder = (
        Path(root).resolve()
        / f"{name}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    )
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8"
    )
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def device(name="auto"):
    import torch

    if str(name) == "auto":
        name = "0" if torch.cuda.is_available() else "cpu"
    if str(name).isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA недоступна. Выполните python audit.py и проверьте PyTorch."
            )
        index = int(name)
        torch.zeros(1, device=f"cuda:{index}").add_(1).item()
        return index
    if name not in ("cpu", "mps"):
        raise ValueError("Укажите auto, номер CUDA, cpu или mps")
    return name


def load_model(path, task, require_tree=True):
    from ultralytics import YOLO

    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"Нужны локальные веса .pt: {path}")
    model = YOLO(str(path))
    if model.task != task:
        raise ValueError(f"Ожидалась задача {task}, в весах {model.task}")
    classes = [
        int(i) for i, name in model.names.items() if name.strip().lower() == "tree"
    ]
    if require_tree and len(classes) != 1:
        raise ValueError(
            "Нужны дообученные веса с классом tree. Базовая YOLO26 COCO его не содержит."
        )
    return model, (classes or [None])[0]
