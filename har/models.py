"""Redes temporais para as seis atividades do HAPT."""

from collections.abc import Mapping
from math import log

import torch
from torch import Tensor, nn

from har.data import HaptError
from har.windows import ACTIVITY_IDS, CHANNELS


class CNN1D(nn.Module):
    """Aplica convoluções temporais a janelas no formato [lote, tempo, canais]."""

    def __init__(self) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(len(CHANNELS), 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, len(ACTIVITY_IDS)))

    def forward(self, windows: Tensor) -> Tensor:
        features = self.convolutions(windows.transpose(1, 2))
        return self.classifier(features.mean(dim=-1))


class RecurrentClassifier(nn.Module):
    """Classifica pelo estado final da recorrência.

    Na versão bidirecional, junta o estado final de cada direção. O da direção reversa termina no primeiro
    instante, depois de percorrer a janela inteira.
    """

    def __init__(self, recurrent: nn.LSTM | nn.GRU) -> None:
        super().__init__()
        self.recurrent = recurrent
        directions = 2 if recurrent.bidirectional else 1
        self.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(recurrent.hidden_size * directions, len(ACTIVITY_IDS)),
        )

    def forward(self, windows: Tensor) -> Tensor:
        outputs, state = self.recurrent(windows)
        if not self.recurrent.bidirectional:
            return self.classifier(outputs[:, -1, :])
        hidden = state[0] if isinstance(state, tuple) else state
        return self.classifier(torch.cat((hidden[-2], hidden[-1]), dim=1))


class TemporalTransformer(nn.Module):
    """Aplica uma camada de autoatenção sobre a janela com posição senoidal fixa."""

    positions: Tensor

    def __init__(self, length: int, d_model: int, heads: int, feedforward: int) -> None:
        super().__init__()
        if heads < 1 or d_model < 1 or d_model % heads:
            raise HaptError("A dimensão do Transformer deve ser positiva e divisível pelo número de cabeças.")
        self.projection = nn.Linear(len(CHANNELS), d_model)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=feedforward, batch_first=True, dropout=0.1,
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(d_model, len(ACTIVITY_IDS)))

        times = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-log(10_000) / d_model))
        angles = times * frequencies
        positions = torch.empty((length, d_model), dtype=torch.float32)
        positions[:, 0::2] = angles.sin()
        positions[:, 1::2] = angles[:, : d_model // 2].cos()
        self.register_buffer("positions", positions)

    def forward(self, windows: Tensor) -> Tensor:
        tokens = self.projection(windows) + self.positions[: windows.shape[1]]
        return self.classifier(self.encoder(tokens).mean(dim=1))


def build_network(name: str, length: int, architecture: Mapping[str, int]) -> nn.Module:
    if name == "cnn1d":
        return CNN1D()
    if name == "lstm":
        return RecurrentClassifier(nn.LSTM(len(CHANNELS), architecture["largura_oculta"], batch_first=True))
    if name == "bilstm":
        return RecurrentClassifier(
            nn.LSTM(len(CHANNELS), architecture["largura_oculta"], batch_first=True, bidirectional=True)
        )
    if name == "gru":
        return RecurrentClassifier(nn.GRU(len(CHANNELS), architecture["largura_oculta"], batch_first=True))
    if name == "transformer":
        return TemporalTransformer(
            length, architecture["d_model"], architecture["cabecas"], architecture["dim_feedforward"],
        )
    raise HaptError(f"Rede desconhecida: {name}.")
