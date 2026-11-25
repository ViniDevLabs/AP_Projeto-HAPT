"""Treino da referência Random Forest e validação com participantes reservados."""

import csv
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
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from har.data import HaptError, file_sha256
from har.evaluate import metrics_from_csv
from har.features import FEATURE_NAMES, extract_statistics
from har.windows import PreparedSplit, WindowRow, load_prepared_splits


def _eligible_examples(
    split: PreparedSplit, name: str
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[WindowRow]]:
    rows = [row for row in split.rows if row.status == "atividade"]
    if not rows:
        raise HaptError(f"A partição {name} não tem janelas de atividade elegíveis.")
    windows = split.windows[[row.row_idx for row in rows]]
    labels = np.asarray([row.activity_id for row in rows], dtype=np.int64)
    return extract_statistics(windows), labels, rows


def train_random_forest(
    protocol: Mapping[str, Any], output: Path, seed: int = 42
) -> tuple[Path, dict]:
    splits, preparation = load_prepared_splits(output, protocol, ("treino", "validacao"))
    features_train, y_train, _ = _eligible_examples(splits["treino"], "treino")
    features_val, y_val, val_rows = _eligible_examples(splits["validacao"], "validacao")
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
    predictions = model.predict(features_val)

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
        with predictions_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["window_id", "subject_id", "experiment_id", "start_sample", "stop_sample", "y_true", "y_pred"]
            )
            for row, truth, predicted in zip(val_rows, y_val, predictions, strict=True):
                writer.writerow(
                    [
                        row.window_id, row.subject_id, row.experiment_id, row.start_sample,
                        row.stop_sample, int(truth), int(predicted),
                    ]
                )

        metrics = metrics_from_csv(predictions_path)
        used_files = {
            f"janelas/{split}.{extension}": preparation["arquivos_sha256"][f"janelas/{split}.{extension}"]
            for split in ("treino", "validacao")
            for extension in ("npz", "csv")
        }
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
            "classes_modelo": model.classes_.tolist(),
            "janelas_treino": len(y_train),
            "janelas_validacao": len(y_val),
            "tempo_treino_segundos": seconds,
            "protocolo_preparo_sha256": preparation["protocolo_preparo_sha256"],
            "arquivos_preparo_sha256": used_files,
            "modelo_sha256": file_sha256(model_path),
        }
        for file_name, payload in (("config.json", record), ("validacao_metricas.json", metrics)):
            (staged / file_name).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        with FileLock(runs / ".execucoes.lock"):
            name = f"rf_base_seed{seed}"
            run = runs / name
            revision = 2
            while run.exists():
                run = runs / f"{name}_{revision:02d}"
                revision += 1
            staged.rename(run)
    return run, metrics
