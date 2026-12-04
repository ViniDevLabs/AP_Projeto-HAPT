"""Seleção dos candidatos do HAPT usando somente as janelas de validação."""

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from filelock import FileLock
from numpy.typing import NDArray

from har.benchmark import benchmark_cpu
from har.data import HaptError, file_sha256
from har.evaluate import classification_metrics, predictions_by_id
from har.train import development_file_hashes
from har.windows import (
    ACTIVITY_IDS,
    PreparedSplit,
    eligible_examples,
    load_normalization,
    load_prepared_splits,
)

FAMILIES = ("rf", "cnn1d", "lstm", "bilstm", "gru", "transformer")
REFERENCE_RUNS = tuple(f"{family}_base_seed42" for family in FAMILIES)
SELECTION_CRITERIA = (
    "f1_macro_arredondado_3_casas_desc",
    "mcc_integral_desc",
    "p95_ms_cpu_asc",
    "identificador_execucao_asc",
)


@dataclass(frozen=True)
class FrozenTest:
    selection: dict
    sha256: str
    prepared: PreparedSplit
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]


def _read_execution(
    output: Path, identifier: str, expected: dict[str, int], preparation: dict
) -> dict:
    run = output / "execucoes" / identifier
    config_path = run / "config.json"
    if not config_path.is_file():
        raise HaptError(f"Execução ausente em {run}. Treine os candidatos antes de congelar.")
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    name = config["modelo"]
    if name not in FAMILIES:
        raise HaptError(f"Família desconhecida na execução {identifier}: {name}.")
    used_files = development_file_hashes(preparation)
    if name != "rf":
        used_files["normalizacao.npz"] = preparation["arquivos_sha256"]["normalizacao.npz"]
    if (
        config["protocolo_preparo_sha256"] != preparation["protocolo_preparo_sha256"]
        or config["arquivos_preparo_sha256"] != used_files
        or config["classes_modelo"] != list(ACTIVITY_IDS)
        or config["janelas_validacao"] != len(expected)
    ):
        raise HaptError(f"A execução {identifier} é incompatível com o preparo atual.")

    artifact = run / ("modelo.joblib" if name == "rf" else "modelo.pt")
    artifact_hash = file_sha256(artifact)
    if artifact_hash != config["modelo_sha256"]:
        raise HaptError(f"O SHA-256 do modelo diverge para {identifier}.")

    predictions_path = run / "validacao_predicoes.csv"
    predictions = predictions_by_id(predictions_path)
    if {key: labels[0] for key, labels in predictions.items()} != expected:
        raise HaptError(f"Os IDs ou rótulos de validação divergem para {identifier}.")
    metrics = classification_metrics(list(expected.values()), [predictions[key][1] for key in expected])
    metrics_path = run / "validacao_metricas.json"
    metrics_bytes = metrics_path.read_bytes()
    saved_metrics = json.loads(metrics_bytes)
    if json.dumps(metrics, sort_keys=True) != json.dumps(saved_metrics, sort_keys=True):
        raise HaptError(f"As métricas salvas divergem das predições de {identifier}.")

    hashes = {
        config_path.relative_to(output).as_posix(): hashlib.sha256(config_bytes).hexdigest(),
        artifact.relative_to(output).as_posix(): artifact_hash,
        predictions_path.relative_to(output).as_posix(): file_sha256(predictions_path),
        metrics_path.relative_to(output).as_posix(): hashlib.sha256(metrics_bytes).hexdigest(),
    }
    return {
        "modelo": name,
        "artefato": artifact.relative_to(output).as_posix(),
        "configuracao": config,
        "metricas_validacao": saved_metrics,
        "arquivos_sha256": hashes,
    }


def _rank(executions: dict[str, dict], latency: dict[str, dict]) -> list[str]:
    def key(identifier: str) -> tuple[float, float, float, str]:
        metrics = executions[identifier]["metricas_validacao"]
        return (-round(metrics["f1_macro"], 3), -metrics["mcc"], latency[identifier]["p95_ms"], identifier)

    return sorted(executions, key=key)


def _pick_candidates(executions: dict[str, dict], latency: dict[str, dict]) -> tuple[dict[str, str], list[str]]:
    missing = set(FAMILIES) - {run["modelo"] for run in executions.values()}
    if missing:
        raise HaptError(f"Faltam candidatos das famílias {', '.join(sorted(missing))}.")
    ranking = _rank(executions, latency)
    candidates = {
        family: next(identifier for identifier in ranking if executions[identifier]["modelo"] == family)
        for family in FAMILIES
    }
    return candidates, [identifier for identifier in ranking if identifier in candidates.values()]


def freeze_candidates(
    protocol: Mapping[str, Any], output: Path, protocol_hash: str, run_ids: Sequence[str] | None = None,
) -> tuple[Path, dict]:
    identifiers = sorted(REFERENCE_RUNS if run_ids is None else run_ids)
    if len(set(identifiers)) != len(identifiers) or any(
        not identifier or identifier in (".", "..") or Path(identifier).name != identifier
        for identifier in identifiers
    ):
        raise HaptError("Informe identificadores de execução distintos em --execucao.")

    splits, preparation = load_prepared_splits(output, protocol, ("validacao",))
    raw_windows, labels, rows = eligible_examples(splits["validacao"], "validacao")
    ids = [row.window_id for row in rows]
    expected = dict(zip(ids, map(int, labels), strict=True))
    if len(expected) != len(ids):
        raise HaptError("O preparo contém IDs duplicados na validação.")
    mean, scale = load_normalization(output, preparation)

    selection_path = output / "selecao.json"
    latency_path = output / "validacao_latencia_cpu.csv"
    with FileLock(output / ".selecao.lock"):
        executions = {
            identifier: _read_execution(output, identifier, expected, preparation)
            for identifier in identifiers
        }
        missing = set(FAMILIES) - {run["modelo"] for run in executions.values()}
        if missing:
            raise HaptError(f"Faltam candidatos das famílias {', '.join(sorted(missing))}.")
        provenance = {
            "protocolo_sha256": protocol_hash,
            "protocolo_preparo_sha256": preparation["protocolo_preparo_sha256"],
            "arquivos_preparo_sha256": preparation["arquivos_sha256"],
            "execucoes_avaliadas": {identifier: run["arquivos_sha256"] for identifier, run in executions.items()},
        }
        if selection_path.exists():
            frozen = json.loads(selection_path.read_text(encoding="utf-8"))
            if frozen["proveniencia"] != provenance:
                raise HaptError(f"A seleção já congelada em {selection_path} tem outras entradas.")
            if not latency_path.is_file() or file_sha256(latency_path) != frozen["benchmark_cpu"]["csv_sha256"]:
                raise HaptError(f"O CSV de latências da seleção diverge em {latency_path}.")
            return selection_path, frozen

        benchmark, samples = benchmark_cpu(output, executions, raw_windows, ids, mean, scale)
        candidates, family_ranking = _pick_candidates(executions, benchmark["por_execucao"])
        frozen = {
            "versao": 1,
            "criterio": list(SELECTION_CRITERIA),
            "proveniencia": provenance,
            "particoes": protocol["particoes"],
            "validacao": {"janelas": len(ids), "window_ids": ids},
            "teste": {"janelas_esperadas": preparation["particoes"]["teste"]["por_status"]["atividade"]},
            "execucoes": executions,
            "candidatos": candidates,
            "ranking_validacao": family_ranking,
            "modelo_demonstracao": executions[family_ranking[0]]["modelo"],
            "benchmark_cpu": benchmark,
        }
        with TemporaryDirectory(prefix=".congelar-", dir=output) as temporary:
            staged_csv = Path(temporary) / latency_path.name
            with staged_csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["execucao", "window_id", "latencia_ms"])
                writer.writerows(samples)
            benchmark["csv"] = latency_path.name
            benchmark["csv_sha256"] = file_sha256(staged_csv)
            staged_json = Path(temporary) / selection_path.name
            staged_json.write_text(json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            staged_csv.replace(latency_path)
            staged_json.replace(selection_path)
    return selection_path, frozen


def _verify_frozen_execution(output: Path, identifier: str, run: dict, hashes: dict[str, str]) -> None:
    family = run["modelo"]
    if not identifier or identifier in (".", "..") or Path(identifier).name != identifier or family not in FAMILIES:
        raise HaptError(f"Identificador ou família inválida na seleção: {identifier}.")
    prefix = f"execucoes/{identifier}"
    config = f"{prefix}/config.json"
    metrics = f"{prefix}/validacao_metricas.json"
    artifact = f"{prefix}/modelo.joblib" if family == "rf" else f"{prefix}/modelo.pt"
    expected = {config, metrics, artifact, f"{prefix}/validacao_predicoes.csv"}
    if (
        run["artefato"] != artifact
        or run["configuracao"]["modelo"] != family
        or run["arquivos_sha256"] != hashes
        or set(hashes) != expected
        or hashes[artifact] != run["configuracao"]["modelo_sha256"]
    ):
        raise HaptError(f"Artefatos incompatíveis com a seleção para {identifier}.")
    for filename, digest in hashes.items():
        if file_sha256(output / filename) != digest:
            raise HaptError(f"O SHA-256 congelado diverge para {filename}.")
    if (
        json.loads((output / config).read_bytes()) != run["configuracao"]
        or json.loads((output / metrics).read_bytes()) != run["metricas_validacao"]
    ):
        raise HaptError(f"A configuração ou as métricas congeladas divergem para {identifier}.")


def load_frozen_test(
    protocol: Mapping[str, Any], output: Path, selection_path: Path, protocol_hash: str,
) -> FrozenTest:
    if not selection_path.is_file():
        raise HaptError(f"Seleção ausente em {selection_path}. Execute congelar primeiro.")
    raw_selection = selection_path.read_bytes()
    selection = json.loads(raw_selection)
    provenance = selection["proveniencia"]
    if selection["versao"] != 1 or selection["criterio"] != list(SELECTION_CRITERIA):
        raise HaptError("Versão ou critério da seleção congelada incompatível.")
    if protocol_hash != provenance["protocolo_sha256"] or selection["particoes"] != protocol["particoes"]:
        raise HaptError("O protocolo atual diverge do protocolo da seleção congelada.")

    executions = selection["execucoes"]
    frozen_files = provenance["execucoes_avaliadas"]
    if executions.keys() != frozen_files.keys():
        raise HaptError("O conjunto de execuções diverge da seleção congelada.")
    for identifier, run in executions.items():
        _verify_frozen_execution(output, identifier, run, frozen_files[identifier])
    candidates, ranking = _pick_candidates(executions, selection["benchmark_cpu"]["por_execucao"])
    if (
        candidates != selection["candidatos"]
        or ranking != selection["ranking_validacao"]
        or executions[ranking[0]]["modelo"] != selection["modelo_demonstracao"]
    ):
        raise HaptError("Os candidatos ou o modelo da demonstração divergem da classificação de validação.")
    timings = output / "validacao_latencia_cpu.csv"
    if file_sha256(timings) != selection["benchmark_cpu"]["csv_sha256"]:
        raise HaptError("O SHA-256 das latências de validação diverge da seleção congelada.")

    splits, preparation = load_prepared_splits(
        output, protocol, ("teste",), frozen_hashes=provenance["arquivos_preparo_sha256"],
    )
    if preparation["protocolo_preparo_sha256"] != provenance["protocolo_preparo_sha256"]:
        raise HaptError("O protocolo de preparo do teste diverge da seleção congelada.")
    test = splits["teste"]
    test_people = {row.subject_id for row in test.rows}
    ids = {row.window_id for row in test.rows}
    count = sum(row.status == "atividade" for row in test.rows)
    if (
        test_people != set(protocol["particoes"]["teste"])
        or len(ids) != len(test.rows)
        or not ids.isdisjoint(selection["validacao"]["window_ids"])
        or count != selection["teste"]["janelas_esperadas"]
    ):
        raise HaptError("Os participantes, IDs ou total elegível do teste divergem do protocolo congelado.")
    mean, scale = load_normalization(output, preparation)
    return FrozenTest(selection, hashlib.sha256(raw_selection).hexdigest(), test, mean, scale)
