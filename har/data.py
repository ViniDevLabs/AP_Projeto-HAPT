"""Localização e preparação da cópia local do HAPT."""

import hashlib
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

from filelock import FileLock


REQUIRED_FILES = (
    "README.txt",
    "activity_labels.txt",
    "features.txt",
    "RawData/labels.txt",
    "Train/subject_id_train.txt",
    "Train/y_train.txt",
    "Test/subject_id_test.txt",
    "Test/y_test.txt",
)
SENSOR_FILENAME = re.compile(r"(acc|gyro)_exp([0-9]+)_user([0-9]+)\.txt")


class HaptError(ValueError):
    """Erro de localização, integridade ou estrutura da base."""


@dataclass(frozen=True)
class HaptConfig:
    cache_dir: Path
    cache_archive: Path
    url: str
    archive_sha256: str
    session_count: int
    neighbor_dir: Path | None = None
    neighbor_archive: Path | None = None

    @classmethod
    def from_protocol(cls, protocol: Mapping[str, Any], repo_root: Path) -> HaptConfig:
        data = protocol["dados"]

        def from_root(key: str) -> Path:
            return (repo_root / Path(data[key]).expanduser()).resolve()

        return cls(
            cache_dir=from_root("pasta_cache"),
            cache_archive=from_root("zip_cache"),
            url=data["url"],
            archive_sha256=data["sha256"],
            session_count=protocol["contagens"]["experimentos"],
            neighbor_dir=from_root("pasta_vizinha") if "pasta_vizinha" in data else None,
            neighbor_archive=from_root("zip_vizinho") if "zip_vizinho" in data else None,
        )


@dataclass(frozen=True)
class HaptDataset:
    root: Path
    origin: str
    archive: Path | None = None


@dataclass(frozen=True)
class SessionFiles:
    experiment_id: int
    subject_id: int
    accelerometer: Path
    gyroscope: Path


def list_sessions(root: Path) -> list[SessionFiles]:
    pairs: dict[tuple[int, int], dict[str, Path]] = {}
    for path in sorted((root / "RawData").glob("*_exp*_user*.txt")):
        match = SENSOR_FILENAME.fullmatch(path.name)
        if match is None or not path.is_file():
            raise HaptError(f"Nome de arquivo de sensor inválido em {path}.")
        sensor, experiment, subject = match.groups()
        key = int(experiment), int(subject)
        entry = pairs.setdefault(key, {})
        if sensor in entry:
            raise HaptError(f"Sensor duplicado no experimento {key[0]}, pessoa {key[1]}: {path}.")
        entry[sensor] = path

    sessions = []
    for (experiment, subject), files in sorted(pairs.items()):
        if set(files) != {"acc", "gyro"}:
            raise HaptError(f"Par de sensores incompleto no experimento {experiment}, pessoa {subject}.")
        sessions.append(SessionFiles(experiment, subject, files["acc"], files["gyro"]))
    return sessions


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _validate_directory(root: Path, session_count: int) -> None:
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise HaptError(f"Faltam arquivos do HAPT em {root}: {', '.join(missing)}.")
    sessions = list_sessions(root)
    if len(sessions) != session_count:
        raise HaptError(f"{root} contém {len(sessions)} pares de sensores. Esperados {session_count}.")


def _find_extracted(config: HaptConfig, data_root: Path | None) -> HaptDataset | None:
    candidates = (
        (config.cache_dir, "cache", config.cache_archive),
        (config.neighbor_dir, "copia_vizinha", config.neighbor_archive),
    )
    if data_root is not None:
        root = data_root.expanduser().resolve()
        _validate_directory(root, config.session_count)
        archive = next((zip_path for folder, _, zip_path in candidates if folder == root), None)
        return HaptDataset(root, "caminho_explicito", archive if archive and archive.is_file() else None)

    for root, origin, archive in candidates:
        if root is None or not root.is_dir():
            continue
        try:
            _validate_directory(root, config.session_count)
        except HaptError:
            continue
        return HaptDataset(root, origin, archive if archive and archive.is_file() else None)
    return None


def resolve_dataset(config: HaptConfig, data_root: Path | None = None) -> HaptDataset:
    """Localiza uma extração disponível para comandos que operam offline."""
    dataset = _find_extracted(config, data_root)
    if dataset is None:
        raise HaptError("Cópia extraída do HAPT indisponível. Execute obter-dados primeiro.")
    return dataset


def _verify_archive(archive: Path, expected_sha256: str) -> None:
    if not is_zipfile(archive):
        raise HaptError(f"ZIP inválido em {archive}.")
    actual = file_sha256(archive)
    if actual != expected_sha256:
        raise HaptError(f"SHA-256 divergente em {archive}. Esperado {expected_sha256}, obtido {actual}.")


def _extract_archive(archive: Path, config: HaptConfig) -> None:
    _verify_archive(archive, config.archive_sha256)
    with TemporaryDirectory(prefix=".hapt-extracao-", dir=config.cache_dir.parent) as staging:
        extracted = Path(staging) / "hapt"
        try:
            with ZipFile(archive) as source:
                for name in source.namelist():
                    member = PurePosixPath(name)
                    if member.is_absolute() or ".." in member.parts or "\\" in name:
                        raise HaptError(f"Caminho inválido no ZIP {archive}: {name}.")
                source.extractall(extracted)
        except BadZipFile as error:
            raise HaptError(f"Falha ao extrair {archive}: {error}.") from error
        _validate_directory(extracted, config.session_count)
        extracted.rename(config.cache_dir)


def _download_archive(config: HaptConfig) -> None:
    config.cache_archive.parent.mkdir(parents=True, exist_ok=True)
    pending = NamedTemporaryFile(
        prefix=f"{config.cache_archive.name}.",
        suffix=".part",
        dir=config.cache_archive.parent,
        delete=False,
    )
    pending_path = Path(pending.name)
    try:
        with pending, urlopen(config.url, timeout=30) as response:
            shutil.copyfileobj(response, pending, length=1024 * 1024)
        _verify_archive(pending_path, config.archive_sha256)
        pending_path.rename(config.cache_archive)
    except OSError as error:
        raise HaptError(f"Falha ao baixar o HAPT de {config.url}: {error}.") from error
    finally:
        pending_path.unlink(missing_ok=True)


def obtain_dataset(config: HaptConfig, data_root: Path | None = None) -> HaptDataset:
    """Reaproveita uma extração ou ZIP. Baixa da UCI quando falta uma cópia local."""
    dataset = _find_extracted(config, data_root)
    if dataset is not None:
        return dataset

    config.cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(config.cache_dir.parent / ".hapt.lock"):
        dataset = _find_extracted(config, data_root)
        if dataset is not None:
            return dataset
        if config.cache_dir.exists():
            raise HaptError(f"Extração incompleta em {config.cache_dir}. Mova a pasta ou use --data-root.")

        errors = []
        for archive in (config.cache_archive, config.neighbor_archive):
            if archive is None or not archive.exists():
                continue
            try:
                _extract_archive(archive, config)
            except HaptError as error:
                errors.append(str(error))
            else:
                return HaptDataset(config.cache_dir, "zip_local", archive)
        if errors:
            raise HaptError(" ".join(errors))

        _download_archive(config)
        _extract_archive(config.cache_archive, config)
        return HaptDataset(config.cache_dir, "download_uci", config.cache_archive)
