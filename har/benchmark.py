"""Medição em CPU do preparo e da classificação de uma janela bruta."""

import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import sklearn
import torch
from numpy.typing import NDArray

from har.inference import cpu_inference, load_predictor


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

    with cpu_inference():
        for identifier, run in runs.items():
            predict = load_predictor(run, output, windows.shape[1], mean, scale)
            for index in range(warmup):
                int(predict(sample[index % len(sample)][None])[0])
            times = []
            for window_id, window in zip(sample_ids, sample, strict=True):
                start = perf_counter_ns()
                int(predict(window[None])[0])
                elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                times.append(elapsed_ms)
                samples.append((identifier, window_id, elapsed_ms))
            timings[identifier] = {
                "mediana_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
            }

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
