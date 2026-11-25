"""Métricas de classificação para os seis IDs básicos do HAPT."""

import csv
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from har.data import HaptError
from har.windows import ACTIVITY_IDS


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
