"""Janelas do HAPT e normalização calculada a partir do treino."""

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from filelock import FileLock
from numpy.typing import NDArray

from har.audit import Annotation, PARTITIONS, read_dataset_index, read_labeled_session
from har.data import HaptDataset, HaptError, file_sha256


CHANNELS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
ACTIVITY_IDS = tuple(range(1, 7))
STATUSES = ("atividade", "transicao", "mista", "sem_anotacao")


@dataclass(frozen=True)
class WindowRow:
    row_idx: int
    window_id: str
    subject_id: int
    experiment_id: int
    split: str
    start_sample: int
    stop_sample: int
    status: str
    activity_id: int | None


@dataclass(frozen=True)
class PreparedSplit:
    windows: NDArray[np.float32]
    rows: list[WindowRow]


def eligible_examples(
    split: PreparedSplit, name: str
) -> tuple[NDArray[np.float32], NDArray[np.int64], list[WindowRow]]:
    rows = [row for row in split.rows if row.status == "atividade"]
    if not rows:
        raise HaptError(f"A partição {name} não tem janelas de atividade elegíveis.")
    if any(row.activity_id not in ACTIVITY_IDS for row in rows):
        raise HaptError(f"A partição {name} contém rótulos inválidos em janelas de atividade.")
    windows = split.windows[[row.row_idx for row in rows]]
    labels = np.asarray([row.activity_id for row in rows], dtype=np.int64)
    return windows, labels, rows


def segment_session(
    signal: NDArray[np.float32],
    annotations: Sequence[Annotation],
    length: int,
    step: int,
) -> tuple[NDArray[np.float32], list[tuple[int, str, int | None]]]:
    """Gera a grade da sessão e classifica cada janela pelo intervalo que a cobre."""
    if length <= 0 or step <= 0:
        raise HaptError("O comprimento e o passo da janela devem ser positivos.")
    if signal.ndim != 2 or signal.shape[1] != len(CHANNELS):
        raise HaptError("A sessão deve ter uma matriz com seis canais.")

    owners = np.full(len(signal), -1, dtype=np.int32)
    previous_stop = 0
    for interval_id, interval in enumerate(annotations):
        first, stop = interval.start_sample, interval.stop_sample
        if not previous_stop <= first < stop <= len(signal) or not 1 <= interval.activity_id <= 12:
            raise HaptError(f"Intervalo inválido para o janelamento, linha {interval.line_number}.")
        owners[first:stop] = interval_id
        previous_stop = stop

    if len(signal) < length:
        return np.empty((0, length, len(CHANNELS)), dtype=np.float32), []

    views = np.lib.stride_tricks.sliding_window_view(signal, length, axis=0)
    windows = np.ascontiguousarray(views[::step].swapaxes(1, 2), dtype=np.float32)
    labels = []
    for first in range(0, len(signal) - length + 1, step):
        stop = first + length
        owner = owners[first]
        if owner >= 0 and owner == owners[stop - 1]:
            activity = annotations[owner].activity_id
            status = "atividade" if activity in ACTIVITY_IDS else "transicao"
            labels.append((first, status, activity))
        elif np.all(owners[first:stop] == -1):
            labels.append((first, "sem_anotacao", None))
        else:
            labels.append((first, "mista", None))
    return windows, labels


def fit_normalization(windows: NDArray[np.float32]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula média e escala por canal nas janelas elegíveis de treino."""
    if windows.ndim != 3 or windows.shape[-1] != len(CHANNELS) or not windows.size:
        raise HaptError("A normalização precisa de janelas de treino com seis canais.")
    mean = windows.mean(axis=(0, 1), dtype=np.float64)
    scale = windows.std(axis=(0, 1), dtype=np.float64, ddof=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def normalize_windows(
    windows: NDArray[np.float32], mean: NDArray[np.float64], scale: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Aplica os parâmetros do treino sem recalculá-los na partição de entrada."""
    return ((windows - mean) / scale).astype(np.float32)


def _protocol_fingerprint(protocol: Mapping[str, Any]) -> str:
    preparation = {
        "sha256_zip": protocol["dados"]["sha256"],
        "frequencia_hz": protocol["sinais"]["frequencia_hz"],
        "anotacoes": protocol["anotacoes"],
        "particoes": protocol["particoes"],
        "janelas": protocol["janelas"],
    }
    canonical = json.dumps(preparation, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_split(directory: Path, name: str, split: PreparedSplit) -> None:
    np.savez_compressed(
        directory / f"{name}.npz",
        X=split.windows,
        window_id=np.asarray([row.window_id for row in split.rows], dtype=str),
    )
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(WindowRow)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in split.rows)


def prepare_windows(dataset: HaptDataset, protocol: Mapping[str, Any], output: Path) -> dict:
    index = read_dataset_index(dataset.root, protocol)
    split_by_subject = {
        person: split for split, people in index.partitions.items() for person in people
    }
    length, step = protocol["janelas"]["comprimento"], protocol["janelas"]["passo"]
    chunks: dict[str, list[NDArray[np.float32]]] = {split: [] for split in PARTITIONS}
    rows: dict[str, list[WindowRow]] = {split: [] for split in PARTITIONS}
    total_samples = 0
    for session in index.sessions:
        experiment, subject = session.experiment_id, session.subject_id
        intervals = index.annotations[experiment, subject]
        acc, gyro = read_labeled_session(session, intervals)
        total_samples += len(acc)
        windows, labels = segment_session(np.concatenate((acc, gyro), axis=1), intervals, length, step)
        split = split_by_subject[subject]
        chunks[split].append(windows)
        for first, status, activity in labels:
            rows[split].append(
                WindowRow(
                    row_idx=len(rows[split]),
                    window_id=f"exp{experiment:02d}_user{subject:02d}_{first:07d}",
                    subject_id=subject,
                    experiment_id=experiment,
                    split=split,
                    start_sample=first,
                    stop_sample=first + length,
                    status=status,
                    activity_id=activity,
                )
            )
    if total_samples != protocol["contagens"]["amostras_brutas"]:
        raise HaptError(f"Contagem de amostras brutas divergente no preparo: {total_samples}.")

    prepared = {
        split: PreparedSplit(np.concatenate(chunks[split], axis=0), rows[split])
        for split in PARTITIONS
    }
    train = prepared["treino"]
    eligible = [row.row_idx for row in train.rows if row.status == "atividade"]
    mean, scale = fit_normalization(train.windows[eligible])
    summary = {
        "versao_hapt": index.version,
        "protocolo_preparo_sha256": _protocol_fingerprint(protocol),
        "janelas": {"comprimento": length, "passo": step},
        "frequencia_hz": protocol["sinais"]["frequencia_hz"],
        "canais": list(CHANNELS),
        "classes": index.classes,
        "normalizacao": {"particao": "treino", "janelas_elegiveis": len(eligible)},
        "particoes": {},
    }
    for name, split in prepared.items():
        status_counts = Counter(row.status for row in split.rows)
        activity_counts = Counter(row.activity_id for row in split.rows if row.status == "atividade")
        summary["particoes"][name] = {
            "total": len(split.rows),
            "por_status": {status: status_counts[status] for status in STATUSES},
            "por_atividade": {label: activity_counts[label] for label in ACTIVITY_IDS},
        }

    directory = output / "dados"
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preparo-", dir=directory) as temporary:
        staged = Path(temporary)
        (staged / "janelas").mkdir()
        for name, split in prepared.items():
            _write_split(staged / "janelas", name, split)
        np.savez(staged / "normalizacao.npz", mean=mean, scale=scale, channels=np.asarray(CHANNELS))
        files = sorted(path.relative_to(staged) for path in staged.rglob("*") if path.is_file())
        summary["arquivos_sha256"] = {name.as_posix(): file_sha256(staged / name) for name in files}
        (staged / "preparo.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with FileLock(directory / ".preparo.lock"):
            (directory / "janelas").mkdir(exist_ok=True)
            for name in files:
                (staged / name).replace(directory / name)
            (staged / "preparo.json").replace(directory / "preparo.json")

    return summary


def _read_split(directory: Path, split: str, summary: dict, people: set[int]) -> PreparedSplit:
    array_name, manifest_name = f"janelas/{split}.npz", f"janelas/{split}.csv"
    for name in (array_name, manifest_name):
        path = directory / name
        if not path.is_file() or file_sha256(path) != summary["arquivos_sha256"][name]:
            raise HaptError(f"Arquivo de janelas ausente ou divergente em {path}. Execute preparar novamente.")

    with np.load(directory / array_name, allow_pickle=False) as archive:
        windows, window_ids = archive["X"], archive["window_id"]
    rows = []
    with (directory / manifest_name).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.append(
                WindowRow(
                    row_idx=int(row["row_idx"]),
                    window_id=row["window_id"],
                    subject_id=int(row["subject_id"]),
                    experiment_id=int(row["experiment_id"]),
                    split=row["split"],
                    start_sample=int(row["start_sample"]),
                    stop_sample=int(row["stop_sample"]),
                    status=row["status"],
                    activity_id=int(row["activity_id"]) if row["activity_id"] else None,
                )
            )
    expected_shape = (len(rows), summary["janelas"]["comprimento"], len(CHANNELS))
    if windows.shape != expected_shape or windows.dtype != np.float32:
        raise HaptError(f"Dimensão ou tipo das janelas divergente na partição {split}.")
    if not np.array_equal(window_ids, [row.window_id for row in rows]):
        raise HaptError(f"IDs do array e do manifesto divergentes na partição {split}.")
    if any(
        row.row_idx != index or row.split != split or row.subject_id not in people
        for index, row in enumerate(rows)
    ):
        raise HaptError(f"Ordem ou participantes do manifesto divergentes na partição {split}.")
    return PreparedSplit(windows, rows)


def load_prepared_splits(
    output: Path, protocol: Mapping[str, Any], splits: Sequence[str],
    *, frozen_hashes: Mapping[str, str] | None = None,
) -> tuple[dict[str, PreparedSplit], dict]:
    """Abre somente as partições solicitadas usando o mesmo manifesto de preparo."""
    directory = output / "dados"
    manifest = directory / "preparo.json"
    if not manifest.is_file():
        raise HaptError(f"Preparo ausente em {directory}. Execute preparar primeiro.")
    if any(split not in PARTITIONS for split in splits):
        raise HaptError("A partição deve ser treino, validacao ou teste.")
    with FileLock(directory / ".preparo.lock"):
        summary = json.loads(manifest.read_text(encoding="utf-8"))
        if summary["protocolo_preparo_sha256"] != _protocol_fingerprint(protocol):
            raise HaptError("A preparação foi feita com outro protocolo. Execute preparar novamente.")
        if frozen_hashes is not None and summary["arquivos_sha256"] != frozen_hashes:
            raise HaptError("Os hashes do preparo divergem da seleção congelada.")
        prepared = {
            split: _read_split(directory, split, summary, set(protocol["particoes"][split]))
            for split in splits
        }
    return prepared, summary


def load_normalization(
    output: Path, summary: Mapping[str, Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lê as estatísticas de treino vinculadas ao manifesto das janelas carregadas."""
    directory = output / "dados"
    path = directory / "normalizacao.npz"
    with FileLock(directory / ".preparo.lock"):
        expected_hash = summary["arquivos_sha256"][path.name]
        if not path.is_file() or file_sha256(path) != expected_hash:
            raise HaptError(f"Normalização ausente ou divergente em {path}. Execute preparar novamente.")
        with np.load(path, allow_pickle=False) as archive:
            mean, scale, channels = archive["mean"], archive["scale"], archive["channels"]
    if (
        summary["normalizacao"]["particao"] != "treino"
        or not np.array_equal(channels, CHANNELS)
        or mean.shape != scale.shape
        or mean.shape != (len(CHANNELS),)
        or mean.dtype != np.float64
        or scale.dtype != np.float64
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or not (scale > 0).all()
    ):
        raise HaptError("Parâmetros de normalização inválidos. Execute preparar novamente.")
    return mean, scale
