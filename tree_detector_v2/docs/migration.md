[← Tree Detector AI 2.3](../README.md)　/　[Утилита миграции](../migrate_v8.py)　/　[Проверки](verification.md)

# Переход с дообученной YOLOv8m на YOLO26m-seg

**Windows · PowerShell · Python 3.11 · NVIDIA CUDA**

> [!TIP]
> Для готовой сегментации скачайте [YOLO26m-seg Aerial для вида сверху](aerial.md). Если исходный детектор потерялся, в [релизе Trees Combined v1](https://github.com/ExStyl1/tree-detector/releases/tag/trees-combined-v1) доступны проверенные копии обеих эпох. Их можно использовать для подсказок и проверки. Для собственного обучения потребуются изображения и разметка.

Сохраните старый `best.pt`. Он пригодится дважды — для поиска пропущенных деревьев в обучающей разметке и для сравнения обеих моделей на одних и тех же снимках.

> [!IMPORTANT]
> **Прямой конвертации `best.pt` из Detect в Segment нет.** YOLOv8m выучила положение рамок. Для границ крон нужны примеры масок и новая сегментационная сеть. Даже при совпадении размеров отдельных слоёв их назначение может отличаться. Утилита использует предсказания старой сети и сохраняет оба набора весов раздельно. Если остался только `best.pt`, сначала восстановите снимки и разметку или подготовьте новые.

| Файл | Для чего нужен | Где использовать |
|---|---|---|
| Старый `runs\…\weights\best.pt` | Дообученная YOLOv8m Detect с классом `tree` | `migrate_v8.py --v8` и `evaluate.py --baseline` |
| `models\sam2.1_t.pt` | Создание черновых контуров по рамкам | `migrate_v8.py` |
| `models\yolo26m-seg.pt` | Стартовые веса COCO | Первое обучение в `train.py` |
| Новый `runs\training_…\crowns\weights\best.pt` | YOLO26m-seg после обучения на проверенных кронах | `predict.py`, интерфейс, сравнение и последующее дообучение |

## 1. Обновите код, сохранив старый проект

Выберите **один способ**. Если в корне уже есть `tree_detector_v2` с локальными изменениями, сохраните её отдельно и распакуйте релиз в свободную папку.

- **Git.** Из корня старой копии проверьте `git status --short --branch`. На чистой ветке `main` выполните `git pull --ff-only origin main`. При конфликте или расхождении истории используйте архив и сохраните свои изменения.
- **ZIP.** Скачайте [Tree-Detector-AI-2.3.zip](https://github.com/ExStyl1/tree-detector/releases/download/v2.3.0/Tree-Detector-AI-2.3.zip) и извлеките из него папку `tree_detector_v2` рядом со старым `main.py`.

Откройте PowerShell в папке с `main.py`. Сначала проверьте старое окружение, источник и список весов. Этот этап ничего не обучает.

```powershell
nvidia-smi
.\.venv\Scripts\python.exe .\tree_detector_v2\audit.py --source .\dataset_combined
Get-ChildItem .\runs -Recurse -File -Filter best.pt | Select-Object FullName,Length,LastWriteTime
```

Если снимки найдены и число рамок правдоподобно, выберите **свою лучшую тренировку** по журналу. Файл с самым новым временем записи может относиться к пробному запуску. Замените путь в первой строке на свой. Загружайте только доверенные веса.

```powershell
$v8 = (Resolve-Path '.\runs\trees\weights\best.pt' -ErrorAction Stop).Path
$src = (Resolve-Path '.\dataset_combined' -ErrorAction Stop).Path
Get-FileHash -Algorithm SHA256 $v8
```

## 2. Подготовьте отдельное окружение и группы

В том же окне пройдите [установку v2](../README.md#2-отдельная-среда), включая `download_models.py`, затем [разделение территорий](../README.md#3-снимки-и-территории). При этом вы перейдёте в `tree_detector_v2`. Для работы нужны `MatMul + torchvision NMS OK: cuda`, оба начальных файла весов и проверенный `datasets\split.csv`.

Если всё уже подготовлено и вы открыли новое окно в **папке v2**, восстановите переменные. Укажите реальный путь к своим весам.

```powershell
$py = ".\.venv\Scripts\python.exe"
$v8 = (Resolve-Path '..\runs\trees\weights\best.pt' -ErrorAction Stop).Path
$src = (Resolve-Path '..\dataset_combined' -ErrorAction Stop).Path
& $py audit.py --weights $v8 models\sam2.1_t.pt models\yolo26m-seg.pt
Import-Csv datasets\split.csv | Group-Object source,split,v8_seen | Select-Object Name,Count
```

Если локальной копии старых весов нет, пропустите команду Resolve-Path для старой модели и после установки среды v2 загрузите её из GitHub. В переменной `$v8` будет путь к эпохе 13, которую выбрал исходный тренер.

```powershell
& $py download_models.py --preset migration
$v8 = (Resolve-Path '.\models\trees-combined-v1-best.pt' -ErrorAction Stop).Path
```

Сохраните одну территорию целиком для независимого `test`. Метка `v8_seen=no` означает, что эта территория прежде не участвовала в обучении и настройке YOLOv8. Если все территории уже использовались, добавьте новые снимки для сравнения. Указывать `no` по догадке нельзя.

## 3. Создайте первые десять черновиков

Запустите из `tree_detector_v2`. Параметры собраны в массив PowerShell, чтобы продолжить обработку с теми же настройками.

```powershell
$review = "datasets\review_v8"
$opts = @("--v8", $v8, "--source", $src, "--manifest", "datasets\split.csv",
          "--project", $review, "--device", "0", "--conf", "0.60", "--imgsz", "1280", "--batch", "8")
& $py migrate_v8.py @opts --limit 10
```

Утилита сначала берёт кадры `train`. Она читает исходные TXT, находит дополнительные рамки класса `tree` и отправляет оба набора подсказок в SAM 2.1. Для `val` и `test` SAM использует только исходные рамки. Каждый результат получает статус `draft`.

- `--conf` задаёт минимальную уверенность старого детектора для подсказок, `--imgsz` управляет размером его входа. Порог 0,60 служит отправной точкой.
- Утилита пропускает рамку при IoU от 0,30 или покрытии от 60% площади меньшей рамки. Исходная разметка имеет приоритет. В густых посадках проверяйте пропуски вручную.
- `--batch` задаёт число рамок на один вызов SAM. При нехватке видеопамяти уменьшите его до 2 или 1.
- Если старые веса недоступны, используйте [генерацию по исходным боксам](../README.md#4-маски-и-проверка) в отдельном проекте.

## 4. Проверьте контуры

```powershell
& $py review.py --project $review
```

Откройте локальную ссылку из терминала. **Белый пунктир** обозначает исходную разметку. **Оранжевый пунктир** с подписью `v8` показывает подсказку детектора. Процент рядом с ней относится к рамке и ничего не говорит о точности контура.

![YOLOv8 нашла объект, SAM предложил зелёный контур для ручной проверки](migration.png)

*Демонстрация на [наземном снимке](https://github.com/ExStyl1/tree-detector/blob/main/examples/field.jpg). На копии с намеренно пропущенной рамкой стандартная YOLOv8m Open Images V7 предложила одно дерево. Здесь зелёным показан черновик SAM до обучения YOLO26.*

Проверьте каждое дерево, удалите ложные маски, разделите слипшиеся кроны и добавьте пропуски. Подтвердите весь кадр или сохраните черновик. Остановите редактор сочетанием Ctrl+C. Если первые контуры совпадают со снимками, продолжите обработку и снова откройте редактор.

```powershell
& $py migrate_v8.py @opts
& $py review.py --project $review
```

Повторный запуск пропускает имеющиеся черновики и ручные правки. Проект хранит контрольные суммы весов, исходных снимков и разметки. При замене весов, изменении порога, размера входа, исходных данных или состава групп выберите другой `$review` и заново соберите `$opts`. После перезапуска PowerShell также восстановите переменные и массив параметров.

## 5. Обучите YOLO26m-seg

После ручной проверки всех кадров остановите редактор. Экспорт требует новый каталог и хотя бы один подтверждённый кадр с деревьями в каждой группе.

```powershell
$data = "datasets\crowns_from_v8"
& $py prepare_dataset.py --project $review --output $data
```

Проверьте сводку экспорта. Запустите одну диагностическую эпоху.

```powershell
& $py train.py --data $data --device 0 --name smoke --epochs 1 --imgsz 640 --batch 1
```

Проверьте разметку на `train_batch0.jpg` и `val_batch0_labels.jpg`, свободную видеопамять и наличие `weights\best.pt`. После успешной проверки начните отдельное обучение от базовой YOLO26m-seg.

```powershell
& $py train.py --data $data --weights models\yolo26m-seg.pt --device 0 --name crowns --epochs 80 --patience 12 --imgsz 768 --batch 2
Get-ChildItem .\runs\training_*\crowns\weights\best.pt | Select-Object FullName,LastWriteTime
```

Используйте путь из выбранного запуска. Вставьте полный путь без дополнительных кавычек в ответ на запрос PowerShell.

```powershell
$best = (Resolve-Path -LiteralPath (Read-Host 'Путь к новому best.pt YOLO26') -ErrorAction Stop).Path
& $py evaluate.py --data $data --weights $best --split val --conf 0.30 --gap 3
```

## 6. Сравните обе модели и выберите рабочую

Подберите параметры на `val` и зафиксируйте их до итоговой проверки. Для всех кадров `test` требуется подтверждённое `v8_seen=no`. Обе модели получат одинаковые кадры и окна.

```powershell
& $py evaluate.py --data $data --weights $best --baseline $v8 --split test --conf 0.30 --gap 3
```

В `runs\evaluation_…\metrics.json` сравните ошибку счёта `count.mae`, полноту и долю раздельно найденных соседей `box.separated_fraction`. Для новой модели отдельно оцените Mask mAP, IoU и Dice. Просмотрите ошибки по территориям в `detect.csv` и `segment.csv`. [Как читать метрики →](../README.md#7-сравнение-моделей)

| Что хотите сделать | Команда из папки v2 |
|---|---|
| Открыть интерфейс и указать новый `best.pt` | `& $py -m streamlit run app.py --server.address 127.0.0.1` |
| Обработать свой снимок | `& $py predict.py --weights $best --source "D:\aerial\field.tif"` |
| Позже дообучить уже полученную YOLO26 на новом проверенном наборе | `& $py train.py --data datasets\crowns_next --weights $best --finetune --name refine --epochs 30 --device 0` |
| Вернуться к старой YOLOv8 в её окружении | `& "..\.venv\Scripts\python.exe" ..\main.py --source ..\examples --weights $v8 --output ..\output\v8_check` |

Сохраните старые веса, CSV с разделением, проверенные маски и отчёты обеих моделей. Решение о переходе принимайте по результатам на реальных аэроснимках. Запуск новой версии сам по себе не гарантирует роста точности.
