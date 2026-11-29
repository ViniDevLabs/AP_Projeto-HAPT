"""Verificação dos sinais, das anotações e das partições do HAPT."""

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from har.data import HaptDataset, HaptError, SessionFiles, file_sha256, list_sessions

PARTITIONS = ("treino", "validacao", "teste")
BASIC_ACTIVITIES = ("Caminhando", "Subindo escadas", "Descendo escadas", "Sentado", "Em pé", "Deitado")


@dataclass(frozen=True)
class Annotation:
    activity_id: int
    start_sample: int
    stop_sample: int
    line_number: int


@dataclass(frozen=True)
class DatasetIndex:
    version: str
    classes: dict[int, str]
    tables: dict
    partitions: dict[str, list[int]]
    annotations: dict[tuple[int, int], list[Annotation]]
    sessions: list[SessionFiles]


def _check_count(label: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise HaptError(f"{label}: esperados {expected}, encontrados {actual}.")


def _read_classes(root: Path) -> dict[int, str]:
    path = root / "activity_labels.txt"
    result: dict[int, str] = {}
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            label, name = line.split(maxsplit=1)
            activity_id = int(label)
        except ValueError as error:
            raise HaptError(f"Rótulo inválido em {path}, linha {index}.") from error
        if activity_id in result:
            raise HaptError(f"ID de atividade {activity_id} duplicado em {path}, linha {index}.")
        result[activity_id] = name.strip()
    if set(result) != set(range(1, 13)):
        raise HaptError(f"{path} deve conter os 12 IDs de atividade do HAPT.")
    return result


def _read_column(path: Path) -> NDArray[np.int64]:
    try:
        array = np.loadtxt(path, dtype=np.int64, ndmin=2)
    except (OSError, ValueError) as error:
        raise HaptError(f"Falha ao ler {path}: {error}.") from error
    if array.shape[0] == 0 or array.shape[1] != 1:
        raise HaptError(f"Esperada uma coluna não vazia de inteiros em {path}.")
    return array[:, 0]


def _read_official_tables(root: Path, classes: dict[int, str], counts: Mapping[str, int]) -> dict:
    features = sum(
        bool(line.strip()) for line in (root / "features.txt").read_text(encoding="utf-8").splitlines()
    )
    _check_count("Atributos tabulares", features, counts["atributos_tabulares"])
    tables = {}
    total_basic = 0
    for directory, suffix, split in (("Train", "train", "desenvolvimento"), ("Test", "test", "teste")):
        folder = root / directory
        labels_path = folder / f"y_{suffix}.txt"
        labels = _read_column(labels_path)
        subjects = _read_column(folder / f"subject_id_{suffix}.txt")
        _check_count(f"Rótulos tabulares em {directory}", len(labels), counts[f"registros_{split}"])
        _check_count(f"IDs de participante em {directory}", len(subjects), len(labels))
        label_counts = Counter(map(int, labels))
        if not label_counts.keys() <= classes.keys():
            raise HaptError(f"Atividade desconhecida em {labels_path}.")
        total_basic += sum(label_counts[activity] for activity in range(1, 7))
        tables[split] = {
            "registros": len(labels),
            "participantes": sorted(set(map(int, subjects))),
            "registros_por_atividade": {
                activity: label_counts[activity] for activity in sorted(classes)
            },
        }
    _check_count("Registros tabulares das seis atividades", total_basic, counts["registros_seis_atividades"])
    return {
        "atributos_por_registro": features,
        "registros": sum(table["registros"] for table in tables.values()),
        "registros_seis_atividades": total_basic,
        **tables,
    }


def _check_partitions(protocol: Mapping[str, Any], official: dict) -> dict[str, list[int]]:
    partitions = {name: sorted(protocol["particoes"][name]) for name in PARTITIONS}
    seen: set[int] = set()
    for name, people in partitions.items():
        if not people or len(people) != len(set(people)):
            raise HaptError(f"A partição {name} deve conter IDs únicos.")
        duplicate = seen.intersection(people)
        if duplicate:
            raise HaptError(f"Participantes em mais de uma partição: {sorted(duplicate)}.")
        seen.update(people)
    if set(partitions["teste"]) != set(official["teste"]["participantes"]):
        raise HaptError("A partição teste deve coincidir com os participantes do teste oficial.")
    development = set(partitions["treino"]) | set(partitions["validacao"])
    if development != set(official["desenvolvimento"]["participantes"]):
        raise HaptError("Treino e validação devem cobrir os participantes oficiais de desenvolvimento.")
    return partitions


def read_annotations(
    root: Path, classes: Mapping[int, str], index_origin: int, inclusive_end: bool
) -> dict[tuple[int, int], list[Annotation]]:
    """Lê as anotações em coordenadas Python com fim exclusivo."""
    annotations: dict[tuple[int, int], list[Annotation]] = defaultdict(list)
    path = root / "RawData" / "labels.txt"
    with path.open(encoding="utf-8") as labels:
        for line_number, line in enumerate(labels, 1):
            if not line.strip():
                continue
            try:
                experiment, subject, activity, start, end = map(int, line.split())
            except ValueError as error:
                raise HaptError(f"Esperadas cinco colunas inteiras em {path}, linha {line_number}.") from error
            first = start - index_origin
            stop = end - index_origin + int(inclusive_end)
            if activity not in classes or not 0 <= first < stop:
                raise HaptError(
                    f"Anotação inválida para exp{experiment:02d}/user{subject:02d}"
                    f" em {path}, linha {line_number}."
                )
            rows = annotations[experiment, subject]
            if rows and first < rows[-1].stop_sample:
                raise HaptError(
                    f"Intervalos sobrepostos ou fora de ordem para exp{experiment:02d}/user{subject:02d}"
                    f" em {path}, linha {line_number}."
                )
            rows.append(Annotation(activity, first, stop, line_number))
    return dict(annotations)


def read_sensor(path: Path) -> NDArray[np.float32]:
    """Lê uma matriz de três eixos e valida os valores do sinal."""
    try:
        signal = np.loadtxt(path, dtype=np.float32, ndmin=2)
    except (OSError, ValueError) as error:
        raise HaptError(f"Falha ao ler {path}: {error}.") from error
    if signal.shape[0] == 0 or signal.shape[1] != 3:
        raise HaptError(f"Esperada uma matriz não vazia de três eixos em {path}.")
    if not np.isfinite(signal).all():
        raise HaptError(f"Valores não finitos em {path}.")
    return signal


def read_labeled_session(
    session: SessionFiles, intervals: list[Annotation]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    acc, gyro = read_sensor(session.accelerometer), read_sensor(session.gyroscope)
    experiment, subject = session.experiment_id, session.subject_id
    if acc.shape != gyro.shape:
        raise HaptError(
            f"Número de amostras divergente no experimento {experiment}, pessoa {subject}."
            f" {session.accelerometer.name} tem {len(acc)} e {session.gyroscope.name} tem {len(gyro)}."
        )
    if intervals and intervals[-1].stop_sample > len(acc):
        raise HaptError(
            f"Anotação excede os sinais no experimento {experiment}, pessoa {subject},"
            f" linha {intervals[-1].line_number} de RawData/labels.txt."
        )
    return acc, gyro


def _plot_session(
    path: Path,
    session: SessionFiles,
    acc: NDArray[np.float32],
    gyro: NDArray[np.float32],
    annotations: list[Annotation],
    signals: Mapping[str, Any],
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    frequency = signals["frequencia_hz"]
    time = np.arange(len(acc)) / frequency
    axes_colors = ("#0072B2", "#D55E00", "#009E73")
    activity_colors = ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377")
    transition_color = "#8C949C"
    figure = Figure(figsize=(11.5, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": (2, 2, 0.48)})

    for axis, signal, label in (
        (axes[0], acc, f"Aceleração ({signals['unidade_acelerometro']})"),
        (axes[1], gyro, f"Velocidade angular ({signals['unidade_giroscopio']})"),
    ):
        for index, (coordinate, color) in enumerate(zip("XYZ", axes_colors)):
            axis.plot(time, signal[:, index], label=coordinate, color=color, linewidth=0.65)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper right", ncols=3)

    timeline = axes[2]
    timeline.set_facecolor("#ECEEF0")
    present = set()
    for interval in annotations:
        activity = interval.activity_id
        present.add(activity)
        color = activity_colors[activity - 1] if activity <= 6 else transition_color
        start = interval.start_sample / frequency
        stop = interval.stop_sample / frequency
        timeline.axvspan(start, stop, color=color, linewidth=0)
        for axis in axes[:2]:
            axis.axvspan(start, stop, color=color, alpha=0.07, linewidth=0, zorder=0)

    legend = [
        Patch(facecolor=color, label=name)
        for activity, (color, name) in enumerate(zip(activity_colors, BASIC_ACTIVITIES), 1)
        if activity in present
    ]
    if present & set(range(7, 13)):
        legend.append(Patch(facecolor=transition_color, label="Transições"))
    legend.append(Patch(facecolor="#ECEEF0", edgecolor="#B2B7BD", label="Sem anotação"))
    timeline.set_yticks([])
    timeline.set_ylabel("Anotação")
    timeline.set_xlabel("Tempo na sessão (s)")
    timeline.set_xlim(0, len(acc) / frequency)
    figure.legend(handles=legend, loc="outside lower center", ncols=4, frameon=False)
    figure.suptitle(f"HAPT  |  Sessão {session.experiment_id:02d} do participante {session.subject_id:02d}")
    figure.savefig(str(path), dpi=160)


def _write_outputs(
    output: Path,
    sessions: list[dict],
    partitions: dict[str, list[int]],
    summary: dict,
    preview: tuple[SessionFiles, NDArray[np.float32], NDArray[np.float32], list[Annotation]],
    signals: Mapping[str, Any],
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".auditoria-", dir=output) as staging_name:
        staging = Path(staging_name)
        preview_session = preview[0]
        figure_name = (
            f"sessao_treino_exp{preview_session.experiment_id:02d}_user{preview_session.subject_id:02d}.png"
        )
        _plot_session(staging / figure_name, *preview, signals)
        summary["figura_sessao_treino"] = f"figuras/{figure_name}"

        with (staging / "sessoes.csv").open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(sessions[0]))
            writer.writeheader()
            writer.writerows(sessions)
        for name, payload in (("particoes.json", partitions), ("auditoria.json", summary)):
            (staging / name).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        (output / "dados").mkdir(exist_ok=True)
        (output / "figuras").mkdir(exist_ok=True)
        (staging / figure_name).replace(output / "figuras" / figure_name)
        for name in ("sessoes.csv", "particoes.json", "auditoria.json"):
            (staging / name).replace(output / "dados" / name)


def read_dataset_index(root: Path, protocol: Mapping[str, Any]) -> DatasetIndex:
    """Verifica a correspondência entre sessões, anotações e partições oficiais."""
    counts = protocol["contagens"]
    metadata = protocol["dados"]
    indexes = protocol["anotacoes"]
    readme = (root / "README.txt").read_text(encoding="latin-1")
    version = re.search(r"^Version\s+(\S+)", readme, re.MULTILINE)
    if version is None or version[1] != metadata["versao"]:
        raise HaptError(f"Versão do HAPT diferente de {metadata['versao']} em {root / 'README.txt'}.")
    classes = _read_classes(root)
    tables = _read_official_tables(root, classes, counts)
    partitions = _check_partitions(protocol, tables)
    annotations = read_annotations(root, classes, indexes["origem_indice"], indexes["fim_inclusivo"])

    sessions = list_sessions(root)
    _check_count("Pares de sensores", len(sessions), counts["experimentos"])
    _check_count("Intervalos rotulados", sum(map(len, annotations.values())), counts["anotacoes"])
    session_keys = {(row.experiment_id, row.subject_id) for row in sessions}
    if session_keys != set(annotations):
        raise HaptError(
            f"Sessões sem anotação: {sorted(session_keys - annotations.keys())}."
            f" Anotações sem sinais: {sorted(annotations.keys() - session_keys)}."
        )
    participants = {person for people in partitions.values() for person in people}
    if {row.subject_id for row in sessions} != participants:
        raise HaptError("Os participantes de RawData divergem das partições oficiais.")
    return DatasetIndex(version[1], classes, tables, partitions, annotations, sessions)


def audit_dataset(dataset: HaptDataset, protocol: Mapping[str, Any], output: Path) -> dict:
    root = dataset.root
    counts = protocol["contagens"]
    metadata = protocol["dados"]
    signals = protocol["sinais"]
    indexes = protocol["anotacoes"]
    index = read_dataset_index(root, protocol)
    split_by_subject = {
        person: split for split, people in index.partitions.items() for person in people
    }
    manifest = []
    total_samples = 0
    preview = None
    for session in index.sessions:
        experiment, subject = session.experiment_id, session.subject_id
        intervals = index.annotations[experiment, subject]
        acc, gyro = read_labeled_session(session, intervals)
        split = split_by_subject[subject]
        total_samples += len(acc)
        manifest.append(
            {
                "experiment_id": experiment,
                "subject_id": subject,
                "split": split,
                "acc_path": session.accelerometer.relative_to(root).as_posix(),
                "gyro_path": session.gyroscope.relative_to(root).as_posix(),
                "n_samples": len(acc),
                "n_annotations": len(intervals),
                "sampling_hz": signals["frequencia_hz"],
                "acc_unit": signals["unidade_acelerometro"],
                "gyro_unit": signals["unidade_giroscopio"],
            }
        )
        if preview is None and split == "treino":
            preview = session, acc, gyro, intervals

    _check_count("Amostras brutas", total_samples, counts["amostras_brutas"])
    if preview is None:
        raise HaptError("Nenhuma sessão de treino está disponível para a figura.")
    summary = {
        "base": {
            "uci_id": metadata["id_uci"],
            "versao": index.version,
            "fonte_oficial": metadata["url"],
            "raiz_entrada": str(root),
            "localizacao": dataset.origin,
            "arquivo_zip": str(dataset.archive) if dataset.archive else None,
            "sha256_zip": file_sha256(dataset.archive) if dataset.archive else None,
            "sha256_zip_esperado": metadata["sha256"],
        },
        "sinais": dict(signals),
        "anotacoes": dict(indexes),
        "classes": index.classes,
        "experimentos": len(index.sessions),
        "amostras_brutas": total_samples,
        "intervalos_anotados": sum(map(len, index.annotations.values())),
        "tabular": index.tables,
        "participantes_por_particao": {split: len(people) for split, people in index.partitions.items()},
    }
    _write_outputs(output, manifest, index.partitions, summary, preview, signals)
    return summary
