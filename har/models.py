"""Redes temporais para as seis atividades do HAPT."""

from torch import Tensor, nn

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
