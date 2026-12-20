# Tree Detector

**Кроны деревьев · вид сверху**　·　[Скачать AI 2.3](https://github.com/ExStyl1/tree-detector/releases/tag/v2.3.0)　·　[Результаты и ограничения](tree_detector_v2/docs/aerial.md)　·　[Дообучение](tree_detector_v2/README.md#5-обучение)

| Задача | Модель | Что скачать |
|:--|:--|:--|
| Контуры отдельных крон, счёт, маски PNG и GeoJSON | **[YOLO26m-seg · Aerial](tree_detector_v2/README.md)** | [Сегментатор](https://github.com/ExStyl1/tree-detector/releases/download/v2.3.0/yolo26m-seg-aerial-v23.pt) |
| Рамки деревьев на аэроснимках | **[YOLOv8m · Trees Combined v1](https://github.com/ExStyl1/tree-detector/releases/tag/trees-combined-v1)** | [best](https://github.com/ExStyl1/tree-detector/releases/download/trees-combined-v1/trees-combined-v1-best.pt) · [last](https://github.com/ExStyl1/tree-detector/releases/download/trees-combined-v1/trees-combined-v1-last.pt) |
| Деревья на обычных фотографиях | [YOLOv8m · Open Images V7](#быстрый-старт) | Автозагрузка при первом запуске `main.py` |

## Аэроснимки за несколько команд

В [инструкции AI 2.3](tree_detector_v2/README.md) есть установка для Windows с CUDA и macOS. Из папки `tree_detector_v2` в окружении с зависимостями выполните

```bash
python download_models.py --preset aerial
python predict.py --source "D:/aerial/photos"
python -m streamlit run app.py --server.address 127.0.0.1
```

Для анализа нужен вертикальный снимок с дрона, самолёта или ортофотоплан. Замените путь на свой файл или папку. Чтобы сначала проверить модель на 32 готовых снимках, выполните `python aerial_eval.py --download`.

| Аэроснимок | Пронумерованные кроны |
|:---:|:---:|
| ![Галле сверху](tree_detector_v2/docs/aerial23/halle.jpg) | ![Маски отдельных деревьев](tree_detector_v2/docs/aerial23/halle-result.jpg) |

*DeepTrees Halle, T. Khan, © GeoBasis-DE/LVermGeo ST 2022. [Источник](https://doi.org/10.5281/zenodo.19695972) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Пример преобразован в RGB и JPEG, справа наложены предсказания.*

> [!NOTE]
> На 32 снимках сверху найдено **712 из 1 240** размеченных деревьев. Точность **68,5%**, полнота **57,4%**. Цель в 90% по обоим показателям не достигнута. С параметрами `--conf 0.15 --tta` модель нашла 759 деревьев при точности 64,4% и полноте 61,2%. [Сравнение с версией 2.2, источники данных и ограничения →](tree_detector_v2/docs/aerial.md)

<details>
<summary><b>Запустить дообученную YOLOv8m на аэроснимке</b></summary>

Из папки `tree_detector_v2` с зависимостями AI 2.3 выполните

```bash
python download_models.py --preset v8
python predict.py --detect --source D:/aerial/photos --imgsz 640 --conf 0.30
```

Для эпохи 23 укажите `--preset v8-last` и передайте `--weights models/trees-combined-v1-last.pt`. На сжатых TIFF используйте `predict.py --detect`. Сохранение с параметрами JPEG в старом `main.py` может завершиться ошибкой Pillow. На Windows без активации замените `python` на `.\.venv\Scripts\python.exe`. [Как использовать эти веса для проверки разметки и перейти к сегментации →](tree_detector_v2/docs/migration.md)

</details>

## Версия 1 · Детекция деревьев

![Детектор деревьев · Python 3.11 · Ultralytics YOLOv8m · Open Images V7](docs/assets/cover.svg)

<p align="center">
  <a href="#быстрый-старт"><b>Быстрый старт</b></a>　·　
  <a href="#веса-модели">Веса модели</a>　·　
  <a href="#свои-снимки">Свои снимки</a>　·　
  <a href="#python-api">Python API</a>　·　
  <a href="docs/training.md"><b>Дообучение →</b></a>
</p>

Модуль ищет отдельные деревья на фотографии или во всей папке. Для каждого дерева он возвращает **координаты рамки и уверенность модели**. Копии с зелёными рамками и русскими подписями сохраняются отдельно от оригиналов.

| [Дерево в поле](examples/field.jpg) | [Два дерева на переднем плане](examples/fort-ord.jpg) |
|:---:|:---:|
| [![Одна рамка. Дерево 81%](docs/result/images/field.jpg)](docs/result/images/field.jpg) | [![Две рамки. Деревья 75% и 84%](docs/result/images/fort-ord.jpg)](docs/result/images/fort-ord.jpg) |
| **1 дерево** · 81% | **2 дерева** · 75% и 84% |

[Открыть JSON для обоих снимков](docs/result/results.json) · [Открыть исходные фотографии](examples/)

> [!NOTE]
> **Можно запускать без обучения.** При первом запуске детектор скачает готовую модель (около 53 МБ). Эта команда запускает стандартную Open Images V7. Для аэроснимков выберите веса из таблицы выше.

## Быстрый старт

Понадобится **Python 3.11**. Клонируйте проект под учётной записью с доступом к репозиторию. Если вы уже распаковали ZIP, откройте терминал в папке с `main.py` и перейдите к установке.

```bash
git clone https://github.com/ExStyl1/tree-detector.git
cd tree-detector
```

### macOS и Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --source examples
```

<details>
<summary><b>Windows · PowerShell</b></summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --source examples
```

В следующих командах заменяйте `python` на `.\.venv\Scripts\python.exe`, а `yolo` — на `.\.venv\Scripts\yolo.exe`. Активация окружения при таком запуске не требуется.

</details>

### Где посмотреть результат

```text
output/
├── images/
│   ├── field.jpg       ← фотография с одной рамкой
│   └── fort-ord.jpg    ← фотография с двумя рамками
└── results.json        ← координаты и уверенность для каждого дерева
```

Это результат контрольного запуска на CPU. Оценки могут немного отличаться в зависимости от оборудования и версии PyTorch. Повторный запуск обновит JSON и одноимённые копии. Чтобы сравнить два запуска, указывайте разные папки через `--output`.

## Веса модели

| Задача | Действие |
|---|---|
| Запустить впервые | Укажите `--source`. [Загрузчик](weights.py) скачает `yolov8m-oiv7.pt` в `models/` и проверит SHA-256. |
| Подготовиться к работе без сети | Установите зависимости и выполните команду ниже. Можно также [скачать файл вручную](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-oiv7.pt) и положить его в `models/`. |
| Использовать свои веса | Передайте `--weights путь/к/best.pt`. Нужен детектор с классом `tree`. [Как его дообучить →](docs/training.md) |

Скачать и проверить модель заранее, без обработки фотографий, можно из корня проекта.

```bash
python -c "from weights import get_weights; print(get_weights())"
```

При следующих запусках программа использует локальный файл. Снимки обрабатываются на вашем компьютере. Папка `models/` и файлы `*.pt` исключены из Git. Проверка контрольной суммы действует для стандартного файла. Подключайте сторонние веса только из доверенных источников.

<details>
<summary><b>Почему выбрана версия Open Images V7</b></summary>

В [Open Images V7](https://docs.ultralytics.com/datasets/detect/open-images-v7/) есть класс `Tree` с индексом `553`. В стандартном наборе [COCO](https://docs.ultralytics.com/datasets/detect/coco/) такого класса нет. Детектор ищет класс по имени в `model.names` и передаёт найденный индекс в [predict](https://docs.ultralytics.com/modes/predict/). Поэтому он поддерживает и дообученные модели YOLOv8 или YOLO11, где единственный класс `tree` имеет индекс `0`.

</details>

## Свои снимки

В новом окне терминала на macOS или Linux сначала выполните `source .venv/bin/activate` в корне проекта. Подставьте пути к своим файлам вместо путей из примера.

```bash
# Один снимок
python main.py --source "input/парк.jpg"

# Вся папка
python main.py --source input --output output/park

# Быстрая проверка на процессоре
python main.py --source input --imgsz 640 --conf 0.35 --device cpu
```

Поддерживаются **JPEG, PNG, BMP, WebP и TIFF**. Программа читает верхний уровень папки и первый кадр многостраничных файлов. Снимки HEIC перед запуском сохраните в JPEG или PNG.

| Параметр | По умолчанию | Когда менять |
|---|---|---|
| `--source` | Обязателен | Передайте путь к файлу или папке. |
| `--output` | `output` | Чтобы сохранять разные запуски отдельно. |
| `--conf` | `0.35` | Повысьте при ложных срабатываниях, снизьте при пропусках. Диапазон от 0 до 1. |
| `--imgsz` | `1280` | Уменьшите для ускорения. Размер входа должен быть кратен 32. Размер копии соответствует оригиналу. |
| `--device` | Автовыбор | `cpu` для процессора, `mps` для Apple Silicon, `0` для первой видеокарты CUDA. |
| `--weights` | YOLOv8m OIV7 | Путь к своему файлу `.pt`. |
| `--font` | Системный | Путь к TTF с кириллицей, если шрифт не найден. |

> [!TIP]
> **Если соседние деревья попали в одну рамку**, попробуйте увеличить `--imgsz`. На снимке Fort Ord при 640 получилась одна рамка, при 1280 — две. В густом лесу модель всё равно может объединять кроны и пропускать дальние деревья. Для таких сцен и для съёмки с дрона [проверьте модель на своих данных](docs/training.md).

## Python API

Создайте один экземпляр `TreeDetector` и используйте его для всех снимков. Метод `detect()` возвращает список деревьев без записи файлов. Метод `process()` дополнительно сохраняет размеченные копии и JSON.

```python
from detector import TreeDetector

detector = TreeDetector(conf=0.35, imgsz=1280)

for tree in detector.detect("examples/field.jpg"):
    print(tree["bbox"], f'{tree["confidence"]:.0%}')

results = detector.process("examples", output="output")
print(sum(row["tree_count"] for row in results))
```

<details>
<summary><b>Как нарисовать рамки на изображении Pillow</b></summary>

```python
from PIL import Image, ImageOps
from detector import TreeDetector

detector = TreeDetector()
with Image.open("examples/field.jpg") as original:
    image = ImageOps.exif_transpose(original).convert("RGB")

trees = detector.detect(image)
marked = detector.draw_boxes(image, trees)
marked.save("output-marked.jpg")
```

</details>

### Формат JSON

Для одного файла и папки формат одинаковый. В массиве по одной записи на каждый успешно прочитанный снимок.

```json
[
  {
    "image": "field.jpg",
    "tree_count": 1,
    "trees": [
      {"id": 1, "bbox": [556, 87, 1171, 565], "confidence": 0.8051747679710388}
    ]
  }
]
```

- `id` — номер дерева внутри снимка, начиная с 1.
- `bbox` — левый верхний и правый нижний углы `[x1, y1, x2, y2]` в пикселях. Начало координат в левом верхнем углу. Для файлов учитывается поворот EXIF.
- `confidence` — уверенность модели от 0 до 1. На изображении она округлена до процента. Калибровка вероятности не проводилась.

Если деревья не найдены, в JSON будут `"tree_count": 0` и `"trees": []`, а копия снимка сохранится без рамок.

## Дообучение на своих фотографиях

Для обучения подготовьте фотографии и разметку с одним классом `tree`. В репозитории есть [шаблон data.yaml](dataset/data.yaml). После обучения новую модель можно подключить одной командой, не меняя исходные веса.

```bash
python main.py --source examples --weights runs/trees/weights/best.pt --output output/custom
```

**[Пошаговая инструкция с разметкой, обучением и оценкой качества →](docs/training.md)**

## Проверка и помощь

<details>
<summary><b>Как запустить тесты</b></summary>

Быстрые проверки с подстановкой ответов модели работают без загрузки весов.

```bash
python -m unittest discover -s tests -v
```

Полная проверка на CPU включает две фотографии и пустой кадр.

```bash
TREE_DETECTOR_INTEGRATION=1 python -m unittest discover -s tests -v
```

В PowerShell выполните `$env:TREE_DETECTOR_INTEGRATION = "1"`, затем `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

</details>

<details>
<summary><b>Что делать при ошибке</b></summary>

- **Не найден шрифт.** Укажите `--font` с путём к файлу TTF или установите DejaVu Sans. В Ubuntu подойдёт пакет `fonts-dejavu-core`.
- **Контрольная сумма не совпала.** Проверьте, что в `models/yolov8m-oiv7.pt` находится полный официальный файл. Для дообученных весов используйте отдельный путь и `--weights`.
- **Пропущен файл.** Программа печатает его имя и переходит к следующему. Проверьте, открывается ли файл.
- **Код завершения.** `0` — успех, `1` — ошибка обработки, `2` — пропущены некоторые снимки или неверный синтаксис команды. Все параметры доступны через `python main.py --help`.

</details>

<details>
<summary><b>Источники фотографий и модель</b></summary>

- [Tree in green wheat field](https://commons.wikimedia.org/wiki/File:Tree_in_green_wheat_field_%28Unsplash%29.jpg) · Unsplash / Wikimedia Commons · CC0.
- [Fort Ord Trees](https://commons.wikimedia.org/wiki/File:Fort_Ord_Trees_%287136291309%29.jpg) · Bob Wick / Bureau of Land Management · Public Domain Mark.
- [Документация Ultralytics](https://docs.ultralytics.com/datasets/detect/open-images-v7/) · [Условия использования](https://www.ultralytics.com/license).

</details>
