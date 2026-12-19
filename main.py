"""Запуск детектора из терминала."""

import argparse
import sys
from pathlib import Path

from detector import TreeDetector, image_files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Поиск деревьев на фотографиях с YOLOv8."
    )
    parser.add_argument(
        "--source", required=True, type=Path, help="Отдельное фото или папка"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output"), help="Папка результатов"
    )
    parser.add_argument(
        "--weights", type=Path, help="Локальные веса .pt с классом Tree"
    )
    parser.add_argument(
        "--conf", type=float, default=0.35, help="Порог уверенности (0.35)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=1280, help="Размер входа YOLO (1280)"
    )
    parser.add_argument(
        "--device", help="Устройство для вычислений: cpu, mps или 0 для CUDA"
    )
    parser.add_argument("--font", type=Path, help="Шрифт TTF с кириллицей")
    args = parser.parse_args(argv)
    try:
        count = len(image_files(args.source))
        detector = TreeDetector(
            weights=args.weights,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            font=args.font,
        )
        results = detector.process(args.source, args.output)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    for item in results:
        print(f"{item['image']} — найдено деревьев: {item['tree_count']}")
    print(
        f"Обработано {len(results)} из {count}. Результаты в {args.output.expanduser().resolve()}"
    )
    return 0 if len(results) == count else 2


if __name__ == "__main__":
    sys.exit(main())
