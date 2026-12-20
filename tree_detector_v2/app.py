"""Local Streamlit workspace for prediction."""

import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
import streamlit as st

from download_models import NEON, NEON21, download, profile
from predict import run_one
from src.common import EXTS, device, fresh, load_model, read_json

st.set_page_config(page_title="Tree Detector AI · Кроны", layout="wide", page_icon="🌲")


@st.cache_resource
def cached(path, modified):
    return load_model(path, "segment")


def archive(folder):
    destination = folder.parent / "trees.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as file:
        for name in folder.rglob("*"):
            if name.is_file():
                file.write(name, name.relative_to(folder))
    return destination


def main():
    st.caption("TREE DETECTOR AI   /   2.2")
    st.title("Кроны деревьев")
    with st.sidebar:
        st.header("Параметры")
        own = Path("models/best.pt")
        release = Path("models") / NEON
        model_path = st.text_input(
            "Сегментационные веса", value=str(own if own.is_file() else release)
        )
        name = Path(model_path.strip('"')).name
        neon = name in (NEON, NEON21)
        size, cutoff, multi = profile(name)
        if neon:
            st.caption(
                f"YOLO26m-seg · NEON {'2.2' if name == NEON else '2.1'}. Проверьте результат на своих снимках."
            )
            if (
                Path(model_path.strip('"')) == release
                and not release.exists()
                and st.button("Скачать веса NEON с GitHub")
            ):
                try:
                    with st.spinner("Загрузка и проверка SHA-256"):
                        download(release.parent, "neon")
                    st.rerun()
                except (OSError, ValueError, requests.RequestException) as exc:
                    st.error(f"Не удалось получить веса. {exc}")
        else:
            st.caption(
                "Нужен обученный класс tree. Для весов YOLOv8 Detect используйте predict.py --detect."
            )
        backend = st.selectbox("Устройство", ["auto", "0", "cpu", "mps"])
        strict = name == NEON and st.toggle(
            "Строгий отбор",
            help="Выводить только уверенные предсказания. Пропусков будет больше.",
        )
        if strict:
            conf, tta = 0.52, True
            st.caption(
                "Порог 0,52 · четыре прохода. На 16 контрольных снимках подтвердились 183 из 191 предсказания. Найдено 19,6% размеченных деревьев."
            )
        else:
            conf = st.slider("Уверенность", 0.01, 1.0, cutoff, 0.01)
            tta = st.checkbox(
                "Два масштаба и отражение",
                value=multi,
                help="Четыре прохода по каждому тайлу. Снимите флажок для ускорения.",
            )
        tile = st.selectbox(
            "Сторона тайла, пикс.",
            [400, 512, 768, 1024, 1280, 1536, 2048, 0],
            index=0 if neon else 4,
            help="0 означает обработку целого кадра. Для ортофотопланов оставьте тайлы.",
        )
        overlap = st.slider("Перекрытие тайлов", 0.05, 0.65, 0.25, 0.05)
        with st.expander("Тонкая настройка"):
            imgsz = (
                size
                if strict
                else st.select_slider(
                    "Вход модели",
                    [320, 384, 512, 640, 768, 960, 1024, 1280],
                    value=size,
                )
            )
            iou = st.slider("IoU рамок в тайле", 0.1, 1.0, 0.65, 0.05)
            merge = st.slider("IoU объединения масок", 0.1, 1.0, 0.45, 0.05)
            area = st.number_input("Минимальная площадь, пикс²", 1, 100000, 16)
            channel = st.text_input("Каналы TIFF в порядке RGB", "1 2 3")
        if tta:
            st.caption(
                "Уверенность учитывает согласие четырёх проходов. Для подсчёта проверьте ложные срабатывания и пропуски."
            )
    mode = st.radio(
        "Источник",
        ["Загрузить снимок", "Локальный файл на этом компьютере"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode.startswith("Загрузить"):
        photo = st.file_uploader(
            "Фотография или ортофотоплан", type=sorted(ext[1:] for ext in EXTS)
        )
        if not photo:
            st.info(
                "Для больших GeoTIFF выберите локальный файл. Программа прочитает его по частям."
            )
            return
        path = None
        identity = hashlib.sha256(photo.getbuffer()).hexdigest()
    else:
        raw = st.text_input("Путь к изображению на машине, где запущено приложение")
        path = Path(raw.strip('"'))
        if not path.is_file() or path.suffix.lower() not in EXTS:
            st.caption("Укажите существующий JPEG, PNG, BMP, WebP или TIFF.")
            return
        identity = (str(path.resolve()), path.stat().st_mtime_ns)
    checkpoint = Path(model_path.strip('"'))
    if not checkpoint.is_file() or checkpoint.suffix.lower() != ".pt":
        st.warning("Скачайте модель NEON или укажите путь к своим весам сегментации.")
        return
    key = (
        identity,
        str(checkpoint.resolve()),
        checkpoint.stat().st_mtime_ns,
        backend,
        conf,
        tta,
        tile,
        overlap,
        imgsz,
        iou,
        merge,
        area,
        channel,
    )
    if st.button("Выделить и подсчитать кроны", type="primary"):
        try:
            bands = list(map(int, channel.split()))
            with st.spinner("Загрузка весов"):
                model, cls = cached(
                    str(checkpoint.resolve()), checkpoint.stat().st_mtime_ns
                )
            settings = {
                "device": device(backend),
                "tile": tile,
                "tta": tta,
                "overlap": overlap,
                "imgsz": imgsz,
                "conf": conf,
                "iou": iou,
                "merge_iou": merge,
                "min_area": area,
                "max_det": 1000,
            }
            bar = st.progress(0, text="Обработка тайлов")
            folder = fresh("runs", "app") / "results"
            with TemporaryDirectory() as temp:
                if path is None:
                    path = Path(temp) / Path(photo.name).name
                    path.write_bytes(photo.getbuffer())
                with model_lock():
                    count = run_one(
                        path, folder, model, cls, settings, bands, bar.progress
                    )
            bar.empty()
            package = archive(folder)
            st.session_state["last"] = (key, folder, count, package)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            st.error(f"Ошибка обработки. {exc}")
            return
    last = st.session_state.get("last")
    if not last or last[0] != key:
        return
    _, folder, count, package = last
    st.metric("Обнаружено крон", count)
    col1, col2 = st.columns(2)
    col1.image(str(folder / "original.jpg"), caption="Исходный снимок", width="stretch")
    col2.image(
        str(folder / "result.jpg"), caption="Маски отдельных крон", width="stretch"
    )
    a, b = st.columns(2)
    a.download_button(
        "Скачать JSON",
        (folder / "results.json").read_bytes(),
        "results.json",
        "application/json",
    )
    if package.stat().st_size < 150 * 2**20:
        b.download_button(
            "Скачать все результаты",
            package.read_bytes(),
            "trees.zip",
            "application/zip",
        )
    st.caption(f"Архив на диске · {package}")
    if count:
        choice = st.number_input("Номер кроны", 1, count, 1)
        tree = read_json(folder / "results.json")["trees"][choice - 1]
        left, right = st.columns([1, 3])
        left.image(str(folder / tree["mask"]), width="stretch")
        right.metric("Уверенность", f"{tree['confidence']:.1%}")
        right.write(f"Площадь {tree['area_px']} пикс²")
        right.write(f"Рамка {tree['bbox']}")


@st.cache_resource
def model_lock():
    import threading

    return threading.Lock()


if __name__ == "__main__":
    main()
