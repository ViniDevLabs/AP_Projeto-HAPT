"""Reprodução das sessões oficiais com emissão no fim de cada janela."""

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from har.audit import (
    BASIC_ACTIVITIES,
    Annotation,
    read_dataset_index,
    read_labeled_session,
)
from har.data import HaptDataset, HaptError
from har.evaluate import describe_errors, write_table
from har.inference import cpu_inference, load_predictor, predict_batches
from har.replay_plot import plot_timeline
from har.report import MODEL_NAMES
from har.selection import load_frozen_test
from har.train import publish_run
from har.windows import ACTIVITY_IDS, CHANNELS, WindowRow, segment_session

DEMO_SESSION = (3, 2)


@dataclass(frozen=True)
class Timeline:
    annotated: NDArray[np.int16]
    assigned: NDArray[np.int16]
    counts: dict[str, int]
    durations: list[dict]
    events: list[dict]


def _transition_event(
    previous: Annotation, current: Annotation, emissions: NDArray[np.int64],
    predictions: NDArray[np.int64], frequency: int,
) -> dict | None:
    first, stop = emissions.searchsorted([current.start_sample, current.stop_sample])
    if first == 0:
        return None
    prior = int(predictions[first - 1])
    event = {
        "from_activity_id": previous.activity_id,
        "to_activity_id": current.activity_id,
        "start_sample": current.start_sample,
        "stop_sample": current.stop_sample,
        "emissao_anterior_amostra": int(emissions[first - 1]),
        "classe_anterior_prevista": prior,
        "status": "sem_acerto",
        "emissao_correta_amostra": None,
        "atraso_segundos": None,
    }
    if prior == current.activity_id:
        event["status"] = "antecipada"
        return event
    hits = np.flatnonzero(predictions[first:stop] == current.activity_id)
    if hits.size:
        hit = int(emissions[first + hits[0]])
        event["status"] = "reconhecida"
        event["emissao_correta_amostra"] = hit
        event["atraso_segundos"] = (hit - current.start_sample) / frequency
    return event


def build_timeline(
    sample_count: int, intervals: Sequence[Annotation],
    emissions: NDArray[np.int64], predictions: NDArray[np.int64], hop: int, frequency: int,
) -> Timeline:
    """Atribui faixas sem sobreposição e mede cada atividade no mesmo domínio observado."""
    if (
        sample_count < 0 or hop <= 0 or frequency <= 0 or emissions.ndim != 1
        or emissions.shape != predictions.shape
        or not np.isin(predictions, ACTIVITY_IDS).all()
        or (emissions.size and (emissions[0] < hop or emissions[-1] > sample_count
                                or np.any(np.diff(emissions) < hop)))
    ):
        raise HaptError("Instantes ou classes inválidos para reprodução da sessão.")

    annotated = np.zeros(sample_count, dtype=np.int16)
    assigned = np.zeros_like(annotated)
    for stop, label in zip(emissions, predictions, strict=True):
        assigned[stop - hop : stop] = label

    switches, observed_samples = 0, 0
    events = []
    previous_basic = None
    previous_stop = 0
    for interval in intervals:
        start, stop = interval.start_sample, interval.stop_sample
        if not previous_stop <= start < stop <= sample_count:
            raise HaptError(f"Intervalo inválido na linha {interval.line_number} das anotações.")
        if start != previous_stop:
            previous_basic = None
        previous_stop = stop
        annotated[start:stop] = interval.activity_id
        if interval.activity_id not in ACTIVITY_IDS:
            continue
        first, end = emissions.searchsorted([start, stop])
        if end - first >= 2:
            switches += int(np.count_nonzero(np.diff(predictions[first:end])))
            observed_samples += int(emissions[end - 1] - emissions[first])
        if previous_basic is not None and previous_basic.activity_id != interval.activity_id:
            event = _transition_event(previous_basic, interval, emissions, predictions, frequency)
            if event is not None:
                events.append(event)
        previous_basic = interval

    basic = np.isin(annotated, ACTIVITY_IDS)
    observed = basic & (assigned != 0)
    real_counts = np.bincount(annotated[observed], minlength=len(ACTIVITY_IDS) + 1)
    predicted_counts = np.bincount(assigned[observed], minlength=len(ACTIVITY_IDS) + 1)
    durations = []
    for label in ACTIVITY_IDS:
        difference = int(predicted_counts[label] - real_counts[label])
        durations.append({
            "activity_id": label,
            "atividade": BASIC_ACTIVITIES[label - 1],
            "real_segundos": int(real_counts[label]) / frequency,
            "prevista_segundos": int(predicted_counts[label]) / frequency,
            "diferenca_segundos": difference / frequency,
            "erro_absoluto_segundos": abs(difference) / frequency,
        })
    counts = {
        "janelas": len(emissions),
        "amostras": sample_count,
        "atividade": int(np.count_nonzero(basic)),
        "atividade_coberta": int(np.count_nonzero(observed)),
        "sem_anotacao": int(np.count_nonzero(annotated == 0)),
        "com_previsao": int(np.count_nonzero(assigned)),
        "trocas_indevidas": switches,
        "tempo_trocas": observed_samples,
    }
    return Timeline(annotated, assigned, counts, durations, events)


def _summary(timelines: Sequence[Timeline], frequency: int) -> dict:
    counts = Counter()
    statuses = Counter()
    delays = []
    for timeline in timelines:
        counts.update(timeline.counts)
        for event in timeline.events:
            statuses[event["status"]] += 1
            if event["status"] == "reconhecida":
                delays.append(event["atraso_segundos"])
    observed_minutes = counts["tempo_trocas"] / (frequency * 60)
    return {
        "sessoes": len(timelines),
        "janelas": counts["janelas"],
        "duracao_segundos": counts["amostras"] / frequency,
        "atividade_segundos": counts["atividade"] / frequency,
        "atividade_coberta_segundos": counts["atividade_coberta"] / frequency,
        "cobertura_atividade": counts["atividade_coberta"] / counts["atividade"] if counts["atividade"] else None,
        "sem_anotacao_segundos": counts["sem_anotacao"] / frequency,
        "com_previsao_segundos": counts["com_previsao"] / frequency,
        "trocas_indevidas": counts["trocas_indevidas"],
        "tempo_observado_trocas_segundos": counts["tempo_trocas"] / frequency,
        "trocas_indevidas_por_minuto": counts["trocas_indevidas"] / observed_minutes if observed_minutes else None,
        "eventos_elegiveis": sum(statuses.values()),
        "eventos_reconhecidos": statuses["reconhecida"],
        "eventos_antecipados": statuses["antecipada"],
        "eventos_sem_acerto": statuses["sem_acerto"],
        "mediana_atraso_segundos": float(np.median(delays)) if delays else None,
    }


def _write_session(
    directory: Path, key: tuple[int, int], signals: NDArray[np.float32], rows: list[WindowRow],
    intervals: list[Annotation], predictions: NDArray[np.int64], hop: int, frequency: int,
) -> None:
    directory.mkdir(parents=True)
    metadata = {"experiment_id": key[0], "subject_id": key[1]}
    write_table(
        directory / "janelas.csv",
        ["experiment_id", "subject_id", "window_id", "start_sample", "stop_sample", "emissao_segundos",
         "faixa_inicio_amostra", "faixa_fim_amostra", "status", "activity_id", "y_pred"],
        ({
            **metadata,
            "window_id": row.window_id,
            "start_sample": row.start_sample,
            "stop_sample": row.stop_sample,
            "emissao_segundos": row.stop_sample / frequency,
            "faixa_inicio_amostra": row.stop_sample - hop,
            "faixa_fim_amostra": row.stop_sample,
            "status": row.status,
            "activity_id": row.activity_id,
            "y_pred": int(prediction),
        } for row, prediction in zip(rows, predictions, strict=True)),
    )
    write_table(
        directory / "anotacoes.csv",
        ["activity_id", "start_sample", "stop_sample", "line_number"],
        (asdict(interval) for interval in intervals),
    )
    np.savez(directory / "sinais.npz", X=signals, canais=np.asarray(CHANNELS), frequencia_hz=frequency)


def replay_frozen_sessions(
    dataset: HaptDataset, protocol: Mapping[str, Any], output: Path, selection_path: Path, protocol_hash: str,
) -> tuple[Path, dict]:
    frozen = load_frozen_test(protocol, output, selection_path, protocol_hash)
    family = frozen.selection["modelo_demonstracao"]
    identifier = frozen.selection["candidatos"][family]
    run = frozen.selection["execucoes"][identifier]
    nickname = MODEL_NAMES.get(family, family)
    length, hop = protocol["janelas"]["comprimento"], protocol["janelas"]["passo"]
    frequency = protocol["sinais"]["frequencia_hz"]
    if not 0 < hop <= length:
        raise HaptError("A reprodução exige um avanço de janela positivo e menor ou igual ao comprimento.")

    with cpu_inference():
        predict = load_predictor(run, output, length, frozen.mean, frozen.scale)
        predictions = predict_batches(predict, frozen.prepared.windows)

    index = read_dataset_index(dataset.root, protocol)
    test_sessions = [session for session in index.sessions if session.subject_id in index.partitions["teste"]]
    rows_by_session = defaultdict(list)
    for row in frozen.prepared.rows:
        rows_by_session[row.experiment_id, row.subject_id].append(row)
    if rows_by_session.keys() - {(session.experiment_id, session.subject_id) for session in test_sessions}:
        raise HaptError("O HAPT extraído e o preparo congelado têm sessões de teste diferentes.")

    timelines, signals_by_session = {}, {}
    by_person = defaultdict(list)
    session_table, durations, events = [], [], []
    with TemporaryDirectory(prefix=".replay-", dir=output) as temporary:
        staged = Path(temporary) / "resultado"
        staged.mkdir()
        for session in test_sessions:
            key = session.experiment_id, session.subject_id
            intervals = index.annotations[key]
            acceleration, angular_velocity = read_labeled_session(session, intervals)
            signals = np.concatenate((acceleration, angular_velocity), axis=1)
            windows, labels = segment_session(signals, intervals, length, hop)
            rows = rows_by_session[key]
            indices = [row.row_idx for row in rows]
            if (
                labels != [(row.start_sample, row.status, row.activity_id) for row in rows]
                or any(row.stop_sample != row.start_sample + length for row in rows)
                or not np.array_equal(windows, frozen.prepared.windows[indices])
            ):
                raise HaptError(f"Os sinais ou rótulos extraídos divergem do preparo na sessão {key}.")
            emitted = np.asarray([row.stop_sample for row in rows], dtype=np.int64)
            session_predictions = predictions[indices]
            timeline = build_timeline(len(signals), intervals, emitted, session_predictions, hop, frequency)
            timelines[key], signals_by_session[key] = timeline, signals
            by_person[key[1]].append(timeline)

            target = staged / "sessoes" / f"exp{key[0]:02d}_user{key[1]:02d}"
            _write_session(target, key, signals, rows, intervals, session_predictions, hop, frequency)
            metadata = {"experiment_id": key[0], "subject_id": key[1]}
            session_table.append({**metadata, **_summary([timeline], frequency)})
            durations.extend({**metadata, **duration} for duration in timeline.durations)
            events.extend({**metadata, **event} for event in timeline.events)

        person_table = [
            {"subject_id": person, **_summary(group, frequency)} for person, group in sorted(by_person.items())
        ]
        write_table(staged / "por_sessao.csv", list(session_table[0]), session_table)
        write_table(staged / "por_pessoa.csv", list(person_table[0]), person_table)
        write_table(staged / "duracoes_por_sessao.csv", list(durations[0]), durations)
        write_table(
            staged / "eventos.csv",
            ["experiment_id", "subject_id", "from_activity_id", "to_activity_id", "start_sample",
             "stop_sample", "emissao_anterior_amostra", "classe_anterior_prevista",
             "status", "emissao_correta_amostra", "atraso_segundos"],
            events,
        )
        demo_key = DEMO_SESSION if DEMO_SESSION in timelines else next(iter(timelines))
        demo_timeline = timelines[demo_key]
        plot_timeline(
            staged / "linha_do_tempo.png", demo_timeline.annotated, demo_timeline.assigned, frequency, nickname,
            f"Sessão {demo_key[0]:02d} · Participante {demo_key[1]:02d} · HAPT",
        )
        recognized = [event for event in events if event["status"] == "reconhecida"]
        demo_event = min(
            recognized,
            key=lambda event: ((event["experiment_id"], event["subject_id"]) != demo_key, event["atraso_segundos"]),
            default=None,
        )
        if demo_event is not None:
            _plot_recognized(staged, demo_event, timelines, frequency, nickname)

        eligible = [row for row in frozen.prepared.rows if row.status == "atividade"]
        analysis = describe_errors(
            eligible, np.asarray([row.activity_id for row in eligible], dtype=np.int64), predictions[[row.row_idx for row in eligible]],
        )
        example = analysis["exemplo_erro"]
        if example is not None:
            _plot_error(staged, example, timelines, signals_by_session, frequency, nickname)
        summary = {
            "selecao_sha256": frozen.sha256,
            "execucao": identifier,
            "frequencia_hz": frequency,
            "comprimento_janela_amostras": length,
            "passo_amostras": hop,
            **_summary(list(timelines.values()), frequency),
            "sessao_demonstracao": {"experiment_id": demo_key[0], "subject_id": demo_key[1]},
            "exemplo_troca": demo_event,
            "exemplo_erro": example,
        }
        (staged / "resumo.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        directory = publish_run(staged, output, "replay")
    return directory, summary


def _plot_recognized(
    directory: Path, event: dict, timelines: dict[tuple[int, int], Timeline], frequency: int, model: str,
) -> None:
    key = event["experiment_id"], event["subject_id"]
    timeline = timelines[key]
    start, hit = event["start_sample"], event["emissao_correta_amostra"]
    previous = BASIC_ACTIVITIES[event["from_activity_id"] - 1]
    current = BASIC_ACTIVITIES[event["to_activity_id"] - 1]
    plot_timeline(
        directory / "troca_bem_acompanhada.png", timeline.annotated, timeline.assigned, frequency, model,
        f"{previous} → {current} · Sessão {key[0]:02d}/{key[1]:02d}",
        bounds=(max(0, start - 4 * frequency), min(len(timeline.annotated), hit + 4 * frequency)),
        markers=[(start, "Início anotado"), (hit, "Emissão correta")],
    )


def _plot_error(
    directory: Path, example: dict, timelines: dict[tuple[int, int], Timeline],
    signals: dict[tuple[int, int], NDArray[np.float32]], frequency: int, model: str,
) -> None:
    key = example["experiment_id"], example["subject_id"]
    timeline = timelines[key]
    start, stop = example["start_sample"], example["stop_sample"]
    expected = BASIC_ACTIVITIES[example["y_true"] - 1]
    predicted = BASIC_ACTIVITIES[example["y_pred"] - 1]
    plot_timeline(
        directory / "caso_erro.png", timeline.annotated, timeline.assigned, frequency, model,
        f"{expected} previsto como {predicted.lower()} · Sessão {key[0]:02d}/{key[1]:02d}",
        bounds=(max(0, start - 4 * frequency), min(len(timeline.annotated), stop + 4 * frequency)),
        markers=[(start, "Início da janela"), (stop, "Emissão")],
        signals=signals[key],
    )
