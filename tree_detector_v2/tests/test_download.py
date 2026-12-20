import hashlib
from unittest.mock import MagicMock

import pytest

import download_models as assets


@pytest.mark.parametrize(
    "preset", ["train", "aerial", "v8", "v8-last", "neon", "neon21", "migration"]
)
def test_presets_verified_and_cached(tmp_path, monkeypatch, preset):
    get = MagicMock()
    monkeypatch.setattr(assets.requests, "get", get)
    data = b"verified"
    checksum = hashlib.sha256(data).hexdigest()
    urls = []
    for name in assets.PRESETS[preset]:
        url, _ = assets.ASSETS[name]
        urls.append(f"{url}/{name}")
        monkeypatch.setitem(assets.ASSETS, name, (url, checksum))
    get.return_value.__enter__.return_value.iter_content.return_value = [data]
    assets.download(tmp_path, preset)
    assets.download(tmp_path, preset)
    assert [c.args[0] for c in get.call_args_list] == urls
    assert {p.name for p in tmp_path.iterdir()} == set(assets.PRESETS[preset])
    assert all(p.read_bytes() == data for p in tmp_path.iterdir())


def test_corrupt_download_and_existing_file(tmp_path, monkeypatch):
    get = MagicMock()
    monkeypatch.setattr(assets.requests, "get", get)
    get.return_value.__enter__.return_value.iter_content.return_value = [b"partial"]
    with pytest.raises(ValueError, match="SHA-256"):
        assets.download(tmp_path, "v8")
    assert not list(tmp_path.iterdir())
    local = tmp_path / assets.V8
    local.write_bytes(b"my local model")
    with pytest.raises(ValueError, match="без изменений"):
        assets.download(tmp_path, "v8")
    assert local.read_bytes() == b"my local model" and get.call_count == 1
