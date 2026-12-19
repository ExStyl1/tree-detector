# Поиск деревьев на фотографиях

Python-модуль на базе **Ultralytics YOLOv8m Open Images V7**. Принимает снимок или папку и для каждого обнаруженного дерева возвращает координаты рамки и уверенность модели. На копиях фотографий рисует зелёные рамки с русскими подписями. Исходные файлы остаются на месте.

![Пример работы на фотографии одиночного дерева в поле. Уверенность модели 81%.](docs/result/images/field.jpg)

[Пример с двумя деревьями](docs/result/images/fort-ord.jpg) · [JSON для обеих фотографий](docs/result/results.json) · [Исходные снимки](examples)

## Быстрый старт

Для повторения проверенного запуска используйте **Python 3.11**. Все команды выполняются из папки проекта. Если уже скачали ZIP с GitHub, распакуйте его и откройте папку с `main.py`. В этом случае первые две команды с клонированием и переходом в каталог пропустите.

### macOS и Linux

```bash
git clone https://github.com/ExStyl1/tree-detector.git
cd tree-detector
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --source examples
```

### Windows PowerShell

```powershell
git clone https://github.com/ExStyl1/tree-detector.git
Set-Location tree-detector
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --source examples
```

В следующих примерах на Windows вместо `python` можно использовать `.\.venv\Scripts\python.exe`. На macOS и Linux при открытии нового терминала повторно активируйте окружение командой `source .venv/bin/activate`.

При первом запуске программа загружает [официальные веса](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-oiv7.pt) размером около 53 МБ в `models/yolov8m-oiv7.pt` и проверяет SHA-256. Сохранённые веса используются повторно. Если сеть недоступна, файл можно заранее положить по этому пути. Фотографии обрабатываются локально.

Откройте **`output/images/`** и **`output/results.json`**. На контрольном запуске на CPU программа нашла одно дерево на `field.jpg` и два дерева на переднем плане на `fort-ord.jpg`. Конкретные оценки могут зависеть от устройства и версии PyTorch.

## Обработка своих фотографий

Замените пути в кавычках. Если в пути есть пробелы, оставьте кавычки.

```bash
# Одна фотография
python main.py --source "input/парк.jpg"

# Все снимки в папке
python main.py --source "input" --output "results/park"

# Меньший размер входа для ускорения на CPU
python main.py --source "input" --imgsz 640 --conf 0.35 --device cpu
```

Программа читает JPG, JPEG, PNG, BMP, WebP, TIF и TIFF на верхнем уровне папки. Для многостраничных файлов обрабатывается первый кадр. Для снимков HEIC сначала сохраните копии в JPEG или PNG.

В папке результатов программа обновляет JSON и одноимённые копии изображений. Старые файлы с другими именами остаются в папке. Чтобы сохранить разные запуски отдельно, указывайте разные значения `--output`.

| Параметр | По умолчанию | Назначение |
|---|---|---|
| `--source` | Обязателен | Путь к изображению или каталогу |
| `--output` | `output` | Папка для JSON и каталога `images` |
| `--conf` | `0.35` | Порог уверенности от 0 до 1. Повышайте при ложных срабатываниях, снижайте при пропусках |
| `--imgsz` | `1280` | Размер входа YOLO, кратный 32. Исходное разрешение выходного изображения сохраняется |
| `--device` | Выбор Ultralytics | `cpu`, `mps` для Apple Silicon или `0` для первой видеокарты CUDA |
| `--weights` | `models/yolov8m-oiv7.pt` | Локальный файл детектора YOLO с классом `Tree`. Используйте только доверенные веса |
| `--font` | Системный шрифт | Путь к TTF с кириллицей, если подписи не отображаются |

Справка доступна по команде `python main.py --help`. Если в Linux нет шрифтов, установите DejaVu Sans, например пакетом `fonts-dejavu-core` в Ubuntu, или укажите `--font`.

При повреждённом файле программа сообщает его имя и переходит к следующему. Код завершения `0` означает успех, `2` — часть изображений пропущена или ошибка синтаксиса команды, `1` — ошибка обработки, например неверный путь или отсутствие читаемых снимков.

## Использование в Python

Импортируйте класс из корня проекта. Один экземпляр загружает веса один раз.

```python
from PIL import Image, ImageOps
from detector import TreeDetector

detector = TreeDetector(conf=0.35, imgsz=1280)

# Только координаты и уверенность, без записи на диск
trees = detector.detect("examples/field.jpg")
for tree in trees:
    print(tree["bbox"], f'{tree["confidence"]:.0%}')

# Разметка уже открытой фотографии
with Image.open("examples/field.jpg") as original:
    image = ImageOps.exif_transpose(original).convert("RGB")
marked = detector.draw_boxes(image, trees)
marked.save("marked.jpg")

# Пакетная обработка с сохранением разметки и JSON
results = detector.process("examples", output="output")
print(sum(row["tree_count"] for row in results))
```

`detect()` принимает путь или объект Pillow и возвращает список деревьев. `process()` возвращает список записей по снимкам и сохраняет его в UTF-8. Для одного файла список также содержит одну запись.

```json
[
  {
    "image": "field.jpg",
    "tree_count": 1,
    "trees": [
      {
        "id": 1,
        "bbox": [556, 87, 1171, 565],
        "confidence": 0.8051747679710388
      }
    ]
  }
]
```

- `id` — номер обнаружения внутри снимка, начиная с 1.
- `bbox` — целые координаты `[x1, y1, x2, y2]` в пикселях. Первая пара задаёт левый верхний угол, вторая — правый нижний. Начало отсчёта в левом верхнем углу. При чтении из файла учитывается поворот EXIF.
- `confidence` — уверенность модели от 0 до 1. Для подписи значение округляется до целого процента. Оценка не проходила калибровку вероятности.
- Если деревья не найдены, запись содержит `"tree_count": 0` и `"trees": []`, а копия снимка сохраняется без рамок.

## Как работает детектор и где возможны ошибки

В [Open Images V7](https://docs.ultralytics.com/datasets/detect/open-images-v7/) есть класс `Tree` с индексом 553. При загрузке программа ищет его по имени в `model.names`. Обычные веса, обученные на [COCO](https://docs.ultralytics.com/datasets/detect/coco/), этого класса не содержат. При замене весов подходит дообученная модель YOLOv8 или YOLO11 для детекции с классом `tree`.

Модуль использует [метод predict](https://docs.ultralytics.com/modes/predict/) и обрабатывает снимки последовательно. Для каждой рамки Pillow добавляет зелёный контур и подпись. У верхнего края кадра подпись переносится внутрь рамки.

На снимках с густым лесом модель может выделять полосу леса целиком, объединять соседние деревья и пропускать дальние кроны. На фотографии Fort Ord размер входа 640 дал одну общую рамку, а 1280 — две. Это наблюдение на одном снимке. Для оценки точности на конкретной местности нужны снимки с ручной разметкой. Для аэрофотосъёмки качество следует проверить отдельно.

## Тесты

Быстрые проверки без загрузки весов после установки зависимостей:

```bash
python -m unittest discover -s tests -v
```

Полная проверка на CPU с двумя фотографиями и пустым кадром в macOS или Linux:

```bash
TREE_DETECTOR_INTEGRATION=1 python -m unittest discover -s tests -v
```

В PowerShell перед запуском тестов задайте `$env:TREE_DETECTOR_INTEGRATION = "1"`.

## Источники примеров

- `field.jpg` — [Tree in green wheat field](https://commons.wikimedia.org/wiki/File:Tree_in_green_wheat_field_(Unsplash).jpg), Unsplash / Wikimedia Commons, CC0.
- `fort-ord.jpg` — [Fort Ord Trees](https://commons.wikimedia.org/wiki/File:Fort_Ord_Trees_(7136291309).jpg), Bob Wick, Bureau of Land Management, Wikimedia Commons, Public Domain Mark.

В каталоге `docs/result` сохранены результаты запуска модели на этих двух снимках. Условия использования Ultralytics и весов опубликованы [на сайте разработчика](https://www.ultralytics.com/license).
