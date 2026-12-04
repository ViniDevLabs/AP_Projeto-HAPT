"""Relatório do teste oficial do HAPT a partir da seleção congelada."""

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from har.audit import BASIC_ACTIVITIES
from har.benchmark import benchmark_cpu
from har.evaluate import (
    classification_metrics,
    describe_errors,
    write_predictions,
    write_table,
)
from har.inference import cpu_inference, load_predictor, predict_batches
from har.report import MODEL_NAMES
from har.selection import load_frozen_test
from har.train import publish_run
from har.windows import ACTIVITY_IDS, eligible_examples

TARGET_F1_MACRO = 0.90


def _plot_confusion(path: Path, metrics: dict, name: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11.8, 5.2), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"Matriz de confusão · {MODEL_NAMES.get(name, name)} · Teste oficial do HAPT")
    labels = ("Caminhando", "Subindo\nescadas", "Descendo\nescadas", "Sentado", "Em pé", "Deitado")
    for axis, values, absolute in zip(
        figure.subplots(1, 2),
        (metrics["matriz_confusao"], metrics["matriz_confusao_normalizada"]),
        (True, False),
        strict=True,
    ):
        matrix = np.asarray(values)
        maximum = matrix.max() if absolute else 1.0
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        axis.set_title("Total de janelas" if absolute else "Percentual por classe anotada")
        axis.set_xticks(range(6), labels, rotation=35, ha="right")
        axis.set_yticks(range(6), labels)
        axis.set(xlabel="Classe prevista", ylabel="Classe anotada")
        for (row, column), value in np.ndenumerate(matrix):
            text = f"{value:d}" if absolute else f"{value:.1%}"
            axis.text(column, row, text, ha="center", va="center",
                      color="white" if value > 0.56 * maximum else "#122a43", fontsize=9)
    figure.savefig(str(path), dpi=155, facecolor="white")


def evaluate_frozen_candidates(
    protocol: Mapping[str, Any], output: Path, selection_path: Path, protocol_hash: str,
) -> tuple[Path, dict]:
    frozen = load_frozen_test(protocol, output, selection_path, protocol_hash)
    selection = frozen.selection
    windows, truth, rows = eligible_examples(frozen.prepared, "teste")
    ids = [row.window_id for row in rows]
    people = np.array([row.subject_id for row in rows])
    participants = sorted(set(people.tolist()))
    runs = {
        identifier: selection["execucoes"][identifier] for identifier in selection["candidatos"].values()
    }
    demo = selection["modelo_demonstracao"]
    reference = selection["candidatos"]["rf"]

    metrics_by_run, errors_by_run = {}, {}
    people_table, class_table = [], []
    with TemporaryDirectory(prefix=".teste-", dir=output) as temporary:
        staged = Path(temporary) / "resultado"
        staged.mkdir()
        with cpu_inference():
            for identifier, run in runs.items():
                directory = staged / identifier
                directory.mkdir()
                predict = load_predictor(run, output, windows.shape[1], frozen.mean, frozen.scale)
                predictions = predict_batches(predict, windows)
                metrics = classification_metrics(truth, predictions)
                metrics_by_run[identifier] = metrics
                errors_by_run[identifier] = describe_errors(rows, truth, predictions)
                write_predictions(directory / "predicoes.csv", rows, truth, predictions)
                (directory / "metricas.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                )
                for label, scores in metrics["por_classe"].items():
                    class_table.append({
                        "execucao": identifier, "activity_id": label, "atividade": BASIC_ACTIVITIES[label - 1],
                        **scores,
                    })
                for person in participants:
                    mask = people == person
                    person_metrics = classification_metrics(truth[mask], predictions[mask])
                    absent = [str(label) for label in ACTIVITY_IDS if person_metrics["por_classe"][label]["suporte"] == 0]
                    people_table.append({
                        "execucao": identifier,
                        "subject_id": person,
                        "suporte": person_metrics["janelas"],
                        "f1_macro": person_metrics["f1_macro"],
                        "mcc": person_metrics["mcc"],
                        "acuracia": person_metrics["acuracia"],
                        "classes_ausentes": ";".join(absent),
                    })

        timing, samples = benchmark_cpu(output, runs, windows, ids, frozen.mean, frozen.scale)
        with (staged / "latencia_cpu.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["execucao", "window_id", "latencia_ms"])
            writer.writerows(samples)
        timing["csv"] = "latencia_cpu.csv"

        comparison = []
        for identifier, run in runs.items():
            validation, test = run["metricas_validacao"], metrics_by_run[identifier]
            config = run["configuracao"]
            comparison.append({
                "modelo": run["modelo"],
                "execucao": identifier,
                "f1_macro_validacao": validation["f1_macro"],
                "mcc_validacao": validation["mcc"],
                "acuracia_validacao": validation["acuracia"],
                "f1_macro_teste": test["f1_macro"],
                "mcc_teste": test["mcc"],
                "acuracia_teste": test["acuracia"],
                "delta_f1_teste_validacao": test["f1_macro"] - validation["f1_macro"],
                "delta_f1_teste_rf": test["f1_macro"] - metrics_by_run[reference]["f1_macro"],
                "delta_mcc_teste_rf": test["mcc"] - metrics_by_run[reference]["mcc"],
                "atingiu_meta_f1_macro": test["f1_macro"] >= TARGET_F1_MACRO,
                "melhor_epoca": config.get("melhor_epoca"),
                "parametros_treinaveis": config.get("parametros_treinaveis"),
                "arvores": config["parametros"].get("n_estimators"),
                "artefato_bytes": (output / run["artefato"]).stat().st_size,
                "tempo_treino_segundos": config["tempo_treino_segundos"],
                **timing["por_execucao"][identifier],
            })
        ranking = sorted(comparison, key=lambda row: (-row["f1_macro_teste"], -row["mcc_teste"], row["execucao"]))
        summary = {
            "selecao_sha256": frozen.sha256,
            "janelas": len(ids),
            "window_ids": ids,
            "participantes": participants,
            "modelo_demonstracao": demo,
            "execucao_demonstracao": selection["candidatos"][demo],
            "meta_f1_macro": TARGET_F1_MACRO,
            "ranking_teste": [row["execucao"] for row in ranking],
            "resultados": comparison,
            "benchmark_cpu": timing,
        }
        write_table(staged / "tabela_modelos.csv", list(comparison[0]), comparison)
        write_table(staged / "por_pessoa.csv", list(people_table[0]), people_table)
        write_table(staged / "por_classe.csv", list(class_table[0]), class_table)
        for name, content in (("resumo.json", summary), ("analise_erros.json", errors_by_run)):
            (staged / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _plot_confusion(
            staged / "matriz_confusao_demonstracao.png", metrics_by_run[selection["candidatos"][demo]], demo,
        )
        directory = publish_run(staged, output, "teste")
    return directory, summary
