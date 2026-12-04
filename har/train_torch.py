"""Treino e validação das redes temporais em janelas do HAPT."""

import csv
import json
import platform
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, Dataset

from har.data import HaptError, file_sha256
from har.evaluate import (
    classification_metrics,
    compare_validation_predictions,
    write_predictions,
)
from har.models import build_network
from har.report import MODEL_NAMES
from har.train import DEVELOPMENT_SPLITS, development_file_hashes, publish_run
from har.windows import (
    ACTIVITY_IDS,
    PreparedSplit,
    eligible_examples,
    load_normalization,
    load_prepared_splits,
    normalize_windows,
)


class WindowDataset(Dataset):
    def __init__(
        self, split: PreparedSplit, name: str, mean: NDArray[np.float64], scale: NDArray[np.float64]
    ) -> None:
        windows, self.labels, self.rows = eligible_examples(split, name)
        self.windows = torch.from_numpy(normalize_windows(windows, mean, scale))
        self.targets = torch.from_numpy(self.labels - ACTIVITY_IDS[0])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        return self.windows[index], self.targets[index], self.rows[index].window_id


class WindowLoader(DataLoader):
    dataset: WindowDataset


def _train_epoch(
    model: nn.Module, loader: WindowLoader, optimizer: torch.optim.Optimizer,
    criterion: nn.Module, device: torch.device,
) -> float:
    model.train()
    total_loss = torch.zeros((), device=device)
    for windows, targets, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(windows.to(device, non_blocking=True))
        loss = criterion(logits, targets.to(device, non_blocking=True))
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(windows)
    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def _evaluate_network(
    model: nn.Module, loader: WindowLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, NDArray[np.int64]]:
    model.eval()
    total_loss = torch.zeros((), device=device)
    predictions = []
    evaluated_ids = []
    for windows, targets, window_ids in loader:
        logits = model(windows.to(device, non_blocking=True))
        total_loss += criterion(logits, targets.to(device, non_blocking=True)) * len(windows)
        predictions.append(logits.argmax(dim=1).cpu().numpy() + ACTIVITY_IDS[0])
        evaluated_ids.extend(window_ids)
    if evaluated_ids != [row.window_id for row in loader.dataset.rows]:
        raise HaptError("A avaliação da rede deve preservar a ordem das janelas.")
    average_loss = total_loss.item() / len(evaluated_ids)
    if not isfinite(average_loss):
        raise HaptError("A perda da rede ficou indefinida durante a avaliação.")
    return average_loss, np.concatenate(predictions)


def _fit_network(
    model: nn.Module, training: WindowLoader, validation: WindowLoader, criterion: nn.Module,
    device: torch.device, params: Mapping[str, Any], checkpoint: Path,
) -> tuple[list[dict], int, NDArray[np.int64]]:
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["taxa_aprendizado"], weight_decay=params["weight_decay"]
    )
    history = []
    best_epoch = 0
    best_f1 = -float("inf")
    for epoch in range(1, params["epocas_maximas"] + 1):
        start = perf_counter()
        loss_train = _train_epoch(model, training, optimizer, criterion, device)
        if not isfinite(loss_train):
            raise HaptError(f"A perda de treino ficou indefinida na época {epoch}.")
        loss_val, predictions = _evaluate_network(model, validation, criterion, device)
        metrics = classification_metrics(validation.dataset.labels, predictions)
        score = metrics["f1_macro"]
        improved = score >= best_f1 + params["ganho_minimo_f1_macro"]
        if improved:
            best_epoch, best_f1, best_predictions = epoch, score, predictions
            torch.save(model.state_dict(), checkpoint)
        history.append({
            "epoca": epoch,
            "perda_treino": loss_train,
            "perda_validacao": loss_val,
            "f1_macro_validacao": score,
            "mcc_validacao": metrics["mcc"],
            "tempo_segundos": perf_counter() - start,
            "checkpoint_aceito": improved,
        })
        if epoch - best_epoch >= params["paciencia"]:
            break
    return history, best_epoch, best_predictions


def _reference_predictions(
    run: Path, preparation: dict, file_hashes: dict[str, str]
) -> Path:
    config_path = run / "config.json"
    predictions = run / "validacao_predicoes.csv"
    if not config_path.is_file() or not predictions.is_file():
        raise HaptError(f"Random Forest de referência ausente em {run}. Treine o RF primeiro.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("modelo") != "rf"
        or config.get("variante") != "base"
        or config.get("protocolo_preparo_sha256") != preparation["protocolo_preparo_sha256"]
        or config.get("arquivos_preparo_sha256") != file_hashes
    ):
        raise HaptError(f"O Random Forest em {run} foi treinado com outro preparo.")
    return predictions


def _save_history(directory: Path, history: list[dict], best_epoch: int, model_name: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with (directory / "historico.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoca"] for row in history]
    figure = Figure(figsize=(10, 3.7), layout="constrained")
    FigureCanvasAgg(figure)
    loss, scores = figure.subplots(1, 2, sharex=True)
    figure.suptitle(f"{MODEL_NAMES.get(model_name, model_name)} · HAPT · Treino e validação")
    loss.plot(epochs, [row["perda_treino"] for row in history], label="Treino")
    loss.plot(epochs, [row["perda_validacao"] for row in history], label="Validação")
    loss.set_ylabel("Entropia cruzada média")
    scores.plot(epochs, [row["f1_macro_validacao"] for row in history], label="F1 macro")
    scores.plot(epochs, [row["mcc_validacao"] for row in history], label="MCC")
    scores.set_ylabel("Métrica de validação")
    for axis in (loss, scores):
        axis.axvline(best_epoch, color="0.4", linestyle="--", label=f"Checkpoint · época {best_epoch}")
        axis.set_xlabel("Época")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.savefig(str(directory / "curvas.png"), dpi=150)


def train_network(
    protocol: Mapping[str, Any], output: Path, model_name: str, seed: int = 42,
    device_name: str = "cuda", reference_rf: Path | None = None,
) -> tuple[Path, dict]:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise HaptError("CUDA indisponível. Execute com acesso à GPU e o perfil uv --extra cuda.")
    params = protocol["redes"]["treino"]
    positive_integers = (params["tamanho_lote"], params["epocas_maximas"], params["paciencia"])
    if not all(type(value) is int and value > 0 for value in positive_integers):
        raise HaptError("Lote, limite de épocas e paciência devem ser inteiros positivos.")
    if not 0 < params["ganho_minimo_f1_macro"] <= 1:
        raise HaptError("O ganho mínimo de F1 macro deve estar no intervalo (0, 1].")

    splits, preparation = load_prepared_splits(output, protocol, DEVELOPMENT_SPLITS)
    mean, scale = load_normalization(output, preparation)
    input_hashes = development_file_hashes(preparation)
    runs = output / "execucoes"
    reference = _reference_predictions(
        reference_rf or runs / f"rf_base_seed{seed}", preparation, input_hashes
    )
    input_hashes["normalizacao.npz"] = preparation["arquivos_sha256"]["normalizacao.npz"]

    torch.manual_seed(seed)
    train = WindowDataset(splits["treino"], "treino", mean, scale)
    val = WindowDataset(splits["validacao"], "validacao", mean, scale)
    loader_options = {
        "batch_size": params["tamanho_lote"],
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
    }
    shuffle_generator = torch.Generator().manual_seed(seed)
    shuffled = WindowLoader(train, shuffle=True, generator=shuffle_generator, **loader_options)
    validation = WindowLoader(val, shuffle=False, **loader_options)
    architecture_key = "recorrentes" if model_name in ("lstm", "bilstm", "gru") else model_name
    architecture = protocol["redes"].get(architecture_key, {})
    model = build_network(model_name, train.windows.shape[1], architecture).to(device)
    criterion = nn.CrossEntropyLoss()

    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{model_name}-", dir=runs) as staging:
        staged = Path(staging) / "execucao"
        staged.mkdir()
        model_path = staged / "modelo.pt"
        start = perf_counter()
        history, best_epoch, best_predictions = _fit_network(
            model, shuffled, validation, criterion, device, params, model_path
        )
        seconds = perf_counter() - start
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        _, predictions = _evaluate_network(model, validation, criterion, device)
        if not np.array_equal(predictions, best_predictions):
            raise HaptError(f"O checkpoint de {model_name} alterou as previsões de validação após a recarga.")
        _, train_predictions = _evaluate_network(
            model, WindowLoader(train, shuffle=False, **loader_options), criterion, device
        )
        train_metrics = classification_metrics(train.labels, train_predictions)

        predictions_path = staged / "validacao_predicoes.csv"
        write_predictions(predictions_path, val.rows, val.labels, predictions)
        rf_metrics, metrics = compare_validation_predictions(reference, predictions_path)
        compared = ("f1_macro", "mcc", "acuracia")
        comparison = {
            "janelas_validacao": metrics["janelas"],
            "execucao_rf": reference.parent.name,
            "predicoes_rf_sha256": file_sha256(reference),
            "rf": {key: rf_metrics[key] for key in compared},
            model_name: {key: metrics[key] for key in compared},
            f"diferenca_{model_name}_menos_rf": {key: metrics[key] - rf_metrics[key] for key in compared},
        }
        stopped_early = len(history) - best_epoch >= params["paciencia"]
        record = {
            "modelo": model_name,
            "variante": "base",
            "semente": seed,
            "dispositivo": str(device),
            "nome_gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "versoes": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda if device.type == "cuda" else None,
            },
            "parametros": {**params, "otimizador": "Adam", "criterio": "CrossEntropyLoss"},
            "arquitetura": dict(architecture),
            "parametros_treinaveis": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "classes_modelo": list(ACTIVITY_IDS),
            "janelas_treino": len(train),
            "janelas_validacao": len(val),
            "melhor_epoca": best_epoch,
            "epocas_executadas": len(history),
            "motivo_encerramento": "parada_antecipada" if stopped_early else "limite_epocas",
            "tempo_treino_segundos": seconds,
            "f1_macro_treino": train_metrics["f1_macro"],
            "diferenca_f1_macro_treino_validacao": train_metrics["f1_macro"] - metrics["f1_macro"],
            "protocolo_preparo_sha256": preparation["protocolo_preparo_sha256"],
            "arquivos_preparo_sha256": input_hashes,
            "modelo_sha256": file_sha256(model_path),
        }
        for name, payload in (
            ("config.json", record), ("validacao_metricas.json", metrics), ("comparacao_rf.json", comparison),
        ):
            (staged / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _save_history(staged, history, best_epoch, model_name)
        run = publish_run(staged, runs, f"{model_name}_base_seed{seed}")
    return run, metrics


def train_cnn1d(
    protocol: Mapping[str, Any], output: Path, seed: int = 42,
    device_name: str = "cuda", reference_rf: Path | None = None,
) -> tuple[Path, dict]:
    return train_network(protocol, output, "cnn1d", seed, device_name, reference_rf)
