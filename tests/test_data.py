from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import pytest

from har import data
from har.data import HaptConfig, HaptError, file_sha256, obtain_dataset, resolve_dataset


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "base_vizinha"
    for name in (*data.REQUIRED_FILES, "RawData/acc_exp01_user01.txt", "RawData/gyro_exp01_user01.txt"):
        file = directory / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("0 0 0\n", encoding="utf-8")

    archive = tmp_path / "base_vizinha.zip"
    with ZipFile(archive, "w") as zipped:
        for file in sorted(directory.rglob("*.txt")):
            zipped.write(file, file.relative_to(directory))

    return HaptConfig(
        cache_dir=tmp_path / "projeto" / "data" / "hapt",
        cache_archive=tmp_path / "projeto" / "data" / "hapt.zip",
        url="https://exemplo.invalid/hapt.zip",
        archive_sha256=file_sha256(archive),
        session_count=1,
        neighbor_dir=directory,
        neighbor_archive=archive,
    )


def forbid_download(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Uma cópia local deveria impedir o download.")

    monkeypatch.setattr(data, "urlopen", fail)


def test_reaproveita_pasta_vizinha(source, monkeypatch):
    forbid_download(monkeypatch)
    located = obtain_dataset(source)
    assert located.root == source.neighbor_dir
    assert located.archive == source.neighbor_archive
    assert resolve_dataset(source) == located
    assert not source.cache_dir.exists()


@pytest.mark.parametrize("usar_zip_cache", [False, True])
def test_extrai_zip_existente(source, monkeypatch, usar_zip_cache):
    forbid_download(monkeypatch)
    if usar_zip_cache:
        source.cache_archive.parent.mkdir(parents=True)
        source.cache_archive.write_bytes(source.neighbor_archive.read_bytes())
        source = replace(source, neighbor_dir=None, neighbor_archive=None)
    else:
        source = replace(source, neighbor_dir=None)

    located = obtain_dataset(source)
    assert located.origin == "zip_local"
    assert located.root == source.cache_dir
    assert (source.cache_dir / "RawData" / "labels.txt").is_file()
    assert obtain_dataset(source).origin == "cache"


def test_baixa_uma_vez_e_reaproveita_cache(source, monkeypatch):
    payload = source.neighbor_archive.read_bytes()
    config = replace(source, neighbor_dir=None, neighbor_archive=None)
    requests = []

    def fetch(url, *, timeout):
        requests.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(data, "urlopen", fetch)
    assert obtain_dataset(config).origin == "download_uci"
    digest = file_sha256(config.cache_archive)
    assert obtain_dataset(config).origin == "cache"
    assert requests == [config.url]
    assert digest == config.archive_sha256
    assert file_sha256(config.cache_archive) == digest


def test_preserva_zip_local_invalido(source, monkeypatch):
    forbid_download(monkeypatch)
    config = replace(source, neighbor_dir=None, archive_sha256="0" * 64)
    with pytest.raises(HaptError, match="SHA-256 divergente"):
        obtain_dataset(config)
    assert source.neighbor_archive.is_file()
    assert not source.cache_dir.exists()


def test_download_invalido_nao_vira_cache(source, monkeypatch):
    config = replace(source, neighbor_dir=None, neighbor_archive=None)
    monkeypatch.setattr(data, "urlopen", lambda url, *, timeout: BytesIO(b"arquivo incompleto"))
    with pytest.raises(HaptError, match="ZIP inválido"):
        obtain_dataset(config)
    assert not config.cache_archive.exists()
    assert not config.cache_dir.exists()
    assert not list(config.cache_archive.parent.glob("*.part"))


def test_pasta_explicita_invalida_exibe_o_caminho(source, monkeypatch, tmp_path):
    forbid_download(monkeypatch)
    with pytest.raises(HaptError, match="Faltam arquivos do HAPT"):
        obtain_dataset(source, tmp_path / "pasta_errada")
