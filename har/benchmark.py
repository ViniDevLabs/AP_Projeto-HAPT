"""Medição em CPU do preparo e da classificação de uma janela bruta."""

import platform
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import sklearn
import torch
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from har.features import extract_statistics
from har.models import build_network
from har.windows import ACTIVITY_IDS, normalize_windows


def _cpu_name() -> str:
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as file:
            for line in file:
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _load_predictor(
    run: dict, output: Path, length: int, mean: NDArray[np.float64], scale: NDArray[np.float64]
) -> Callable[[NDArray[np.float32]], int]:
    path = output / run["artefato"]
    if run["modelo"] == "rf":
        forest = joblib.load(path)
        forest.n_jobs = 1

        def predict_forest(window: NDArray[np.float32]) -> int:
            return int(forest.predict(extract_statistics(window[None]))[0])

        return predict_forest

    architecture = run["configuracao"].get("arquitetura", {})
    network = build_network(run["modelo"], length, architecture)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    network.eval()

    def predict_network(window: NDArray[np.float32]) -> int:
        signals = torch.from_numpy(normalize_windows(window[None], mean, scale))
        return network(signals).argmax(dim=1).item() + ACTIVITY_IDS[0]

    return predict_network


def benchmark_cpu(
    output: Path, runs: dict[str, dict], windows: NDArray[np.float32], window_ids: list[str],
    mean: NDArray[np.float64], scale: NDArray[np.float64],
) -> tuple[dict, list[tuple[str, str, float]]]:
    indices = np.linspace(0, len(windows) - 1, min(500, len(windows)), dtype=int)
    sample = windows[indices]
    sample_ids = [window_ids[index] for index in indices]
    warmup = 50
    timings = {}
    samples = []

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.inference_mode():
            for identifier, run in runs.items():
                predict = _load_predictor(run, output, windows.shape[1], mean, scale)
                for index in range(warmup):
                    predict(sample[index % len(sample)])
                times = []
                for window_id, window in zip(sample_ids, sample, strict=True):
                    start = perf_counter_ns()
                    predict(window)
                    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                    times.append(elapsed_ms)
                    samples.append((identifier, window_id, elapsed_ms))
                timings[identifier] = {
                    "mediana_ms": float(np.median(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                }
    finally:
        torch.set_num_threads(previous_threads)

    summary = {
        "cpu": _cpu_name(),
        "threads": 1,
        "janelas_medidas": len(sample),
        "chamadas_aquecimento": warmup,
        "versoes": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "por_execucao": timings,
    }
    return summary, samples
