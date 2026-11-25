"""Métricas de classificação para os seis IDs básicos do HAPT."""

import csv
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from har.data import HaptError
from har.windows import ACTIVITY_IDS, WindowRow


def write_predictions(
    path: Path, rows: list[WindowRow], truth: NDArray[np.int64], predictions: NDArray[np.int64]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["window_id", "subject_id", "experiment_id", "start_sample", "stop_sample", "y_true", "y_pred"]
        )
        for row, expected, predicted in zip(rows, truth, predictions, strict=True):
            writer.writerow(
                [
                    row.window_id, row.subject_id, row.experiment_id, row.start_sample,
                    row.stop_sample, int(expected), int(predicted),
                ]
            )


def classification_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict:
    truth, predicted = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or truth.shape != predicted.shape or not truth.size:
        raise HaptError("As métricas exigem dois vetores não vazios de mesmo tamanho.")
    if not np.isin(truth, ACTIVITY_IDS).all() or not np.isin(predicted, ACTIVITY_IDS).all():
        raise HaptError("Os rótulos da avaliação devem estar entre 1 e 6.")

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=ACTIVITY_IDS, zero_division=0
    )
    return {
        "janelas": len(truth),
        "classes": list(ACTIVITY_IDS),
        "acuracia": float(accuracy_score(truth, predicted)),
        "f1_macro": float(f1_score(truth, predicted, labels=ACTIVITY_IDS, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(truth, predicted)),
        "por_classe": {
            label: {
                "precisao": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "suporte": int(support[index]),
            }
            for index, label in enumerate(ACTIVITY_IDS)
        },
        "matriz_confusao": confusion_matrix(truth, predicted, labels=ACTIVITY_IDS).tolist(),
        "matriz_confusao_normalizada": confusion_matrix(
            truth, predicted, labels=ACTIVITY_IDS, normalize="true"
        ).tolist(),
    }


def metrics_from_csv(path: Path) -> dict:
    truth = []
    predicted = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            truth.append(int(row["y_true"]))
            predicted.append(int(row["y_pred"]))
    return classification_metrics(truth, predicted)


def _predictions_by_id(path: Path) -> dict[str, tuple[int, int]]:
    predictions = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            window_id = row["window_id"]
            if not window_id or window_id in predictions:
                raise HaptError(f"ID de janela vazio ou duplicado em {path}.")
            predictions[window_id] = (int(row["y_true"]), int(row["y_pred"]))
    return predictions


def compare_validation_predictions(reference: Path, candidate: Path) -> tuple[dict, dict]:
    """Calcula as duas métricas completas sobre os mesmos IDs e rótulos de validação."""
    reference_rows = _predictions_by_id(reference)
    candidate_rows = _predictions_by_id(candidate)
    if reference_rows.keys() != candidate_rows.keys():
        raise HaptError("A referência e o candidato devem prever os mesmos IDs de validação.")
    if any(reference_rows[key][0] != truth for key, (truth, _) in candidate_rows.items()):
        raise HaptError("Os rótulos de validação divergem para os mesmos IDs de janela.")
    truth = [label for label, _ in candidate_rows.values()]
    return (
        classification_metrics(truth, [reference_rows[key][1] for key in candidate_rows]),
        classification_metrics(truth, [prediction for _, prediction in candidate_rows.values()]),
    )
