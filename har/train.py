"""Treino da referência Random Forest e validação com participantes reservados."""

import json
import platform
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import sklearn
from filelock import FileLock
from sklearn.ensemble import RandomForestClassifier

from har.data import HaptError, file_sha256
from har.evaluate import metrics_from_csv, write_predictions
from har.features import FEATURE_NAMES, extract_statistics
from har.windows import eligible_examples, load_prepared_splits

DEVELOPMENT_SPLITS = ("treino", "validacao")


def development_file_hashes(preparation: dict) -> dict[str, str]:
    return {
        f"janelas/{split}.{extension}": preparation["arquivos_sha256"][f"janelas/{split}.{extension}"]
        for split in DEVELOPMENT_SPLITS
        for extension in ("npz", "csv")
    }


def publish_run(staged: Path, runs: Path, name: str) -> Path:
    with FileLock(runs / ".execucoes.lock"):
        run = runs / name
        revision = 2
        while run.exists():
            run = runs / f"{name}_{revision:02d}"
            revision += 1
        staged.rename(run)
    return run


def train_random_forest(
    protocol: Mapping[str, Any], output: Path, seed: int = 42
) -> tuple[Path, dict]:
    splits, preparation = load_prepared_splits(output, protocol, DEVELOPMENT_SPLITS)
    train_windows, y_train, _ = eligible_examples(splits["treino"], "treino")
    val_windows, y_val, val_rows = eligible_examples(splits["validacao"], "validacao")
    features_train = extract_statistics(train_windows)
    features_val = extract_statistics(val_windows)
    model = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        bootstrap=True,
        max_features="sqrt",
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=4,
        random_state=seed,
    )
    start = perf_counter()
    model.fit(features_train, y_train)
    seconds = perf_counter() - start
    predictions = np.asarray(model.predict(features_val), dtype=np.int64)

    runs = output / "execucoes"
    runs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rf-", dir=runs) as staging:
        staged = Path(staging) / "execucao"
        staged.mkdir()
        model_path = staged / "modelo.joblib"
        joblib.dump(model, model_path)
        reloaded = joblib.load(model_path)
        if not np.array_equal(reloaded.predict(features_val), predictions):
            raise HaptError("A recarga do Random Forest alterou as previsões de validação.")

        predictions_path = staged / "validacao_predicoes.csv"
        write_predictions(predictions_path, val_rows, y_val, predictions)
        metrics = metrics_from_csv(predictions_path)
        record = {
            "modelo": "rf",
            "variante": "base",
            "semente": seed,
            "dispositivo": "cpu",
            "versoes": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "parametros": model.get_params(),
            "atributos": list(FEATURE_NAMES),
            "classes_modelo": np.asarray(model.classes_).tolist(),
            "janelas_treino": len(y_train),
            "janelas_validacao": len(y_val),
            "tempo_treino_segundos": seconds,
            "protocolo_preparo_sha256": preparation["protocolo_preparo_sha256"],
            "arquivos_preparo_sha256": development_file_hashes(preparation),
            "modelo_sha256": file_sha256(model_path),
        }
        for file_name, payload in (("config.json", record), ("validacao_metricas.json", metrics)):
            (staged / file_name).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        run = publish_run(staged, runs, f"rf_base_seed{seed}")
    return run, metrics
