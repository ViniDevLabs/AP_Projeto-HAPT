"""Atributos estatísticos para o Random Forest."""

import numpy as np
from numpy.typing import NDArray

from har.data import HaptError
from har.windows import CHANNELS

STATISTICS = ("mean", "std", "min", "max", "rms")
FEATURE_NAMES = tuple(f"{channel}_{statistic}" for channel in CHANNELS for statistic in STATISTICS)


def extract_statistics(windows: NDArray[np.float32]) -> NDArray[np.float64]:
    """Gera 30 atributos com as cinco estatísticas de cada canal bruto."""
    if windows.ndim != 3 or windows.shape[-1] != len(CHANNELS) or windows.shape[1] == 0:
        raise HaptError("Esperadas janelas com formato [janelas, tempo, seis canais].")
    values = (
        windows.mean(axis=1, dtype=np.float64),
        windows.std(axis=1, dtype=np.float64, ddof=0),
        windows.min(axis=1),
        windows.max(axis=1),
        np.sqrt(np.square(windows, dtype=np.float64).mean(axis=1)),
    )
    return np.stack(values, axis=2, dtype=np.float64).reshape(len(windows), len(FEATURE_NAMES))
