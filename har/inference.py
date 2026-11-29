"""Recarga e inferência em CPU dos modelos congelados."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from har.features import extract_statistics
from har.models import build_network
from har.windows import ACTIVITY_IDS, normalize_windows

Predictor = Callable[[NDArray[np.float32]], NDArray[np.int64]]


@contextmanager
def cpu_inference() -> Generator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.inference_mode():
            yield
    finally:
        torch.set_num_threads(previous_threads)


def load_predictor(
    run: dict, output: Path, length: int, mean: NDArray[np.float64], scale: NDArray[np.float64],
) -> Predictor:
    path = output / run["artefato"]
    if run["modelo"] == "rf":
        forest = joblib.load(path)
        forest.n_jobs = 1

        def predict_forest(windows: NDArray[np.float32]) -> NDArray[np.int64]:
            return forest.predict(extract_statistics(windows))

        return predict_forest

    architecture = run["configuracao"].get("arquitetura", {})
    network = build_network(run["modelo"], length, architecture)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    network.eval()

    def predict_network(windows: NDArray[np.float32]) -> NDArray[np.int64]:
        signals = torch.from_numpy(normalize_windows(windows, mean, scale))
        return network(signals).argmax(dim=1).numpy() + ACTIVITY_IDS[0]

    return predict_network


def predict_batches(predict: Predictor, windows: NDArray[np.float32], batch_size: int = 64) -> NDArray[np.int64]:
    if not len(windows):
        return np.empty(0, dtype=np.int64)
    return np.concatenate([predict(windows[start : start + batch_size]) for start in range(0, len(windows), batch_size)])
