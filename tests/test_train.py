import json

import numpy as np

from har import train
from har.evaluate import metrics_from_csv
from har.features import FEATURE_NAMES, extract_statistics
from har.windows import PreparedSplit, WindowRow


def test_atributos_mantem_ordem_dos_canais_e_rms():
    windows = np.full((1, 2, 6), 3, dtype=np.float32)
    windows[0, :, 1] = [-1, 3]
    result = extract_statistics(windows)
    assert result.shape == (1, 30)
    assert FEATURE_NAMES[:6] == (
        "acc_x_mean", "acc_x_std", "acc_x_min", "acc_x_max", "acc_x_rms", "acc_y_mean"
    )
    np.testing.assert_array_equal(result[0, :5], [3, 0, 3, 3, 3])
    np.testing.assert_allclose(result[0, 5:10], [1, 2, -1, 3, np.sqrt(5)])


def test_random_forest_abre_apenas_desenvolvimento_e_persiste_validacao(tmp_path, monkeypatch):
    def make_split(name, person):
        windows = np.broadcast_to(
            np.arange(1, 8, dtype=np.float32)[:, None, None], (7, 128, 6)
        ).copy()
        rows = [
            WindowRow(
                index, f"exp{person:02d}_user{person:02d}_{index * 64:07d}", person, person, name,
                index * 64, index * 64 + 128, "atividade" if index < 6 else "transicao",
                index + 1,
            )
            for index in range(7)
        ]
        return PreparedSplit(windows, rows)

    data = {"treino": make_split("treino", 1), "validacao": make_split("validacao", 2)}

    def load(output, protocol, splits):
        assert splits == ("treino", "validacao")
        return data, {
            "protocolo_preparo_sha256": "preparo-sintetico",
            "arquivos_sha256": {
                f"janelas/{split}.{extension}": "arquivo-sintetico"
                for split in splits
                for extension in ("npz", "csv")
            },
        }

    monkeypatch.setattr(train, "load_prepared_splits", load)
    run, _ = train.train_random_forest({}, tmp_path)
    saved = json.loads((run / "validacao_metricas.json").read_text(encoding="utf-8"))
    from_predictions = metrics_from_csv(run / "validacao_predicoes.csv")
    assert saved["f1_macro"] == from_predictions["f1_macro"]
    assert saved["janelas"] == 6
    assert (run / "modelo.joblib").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["janelas_treino"] == config["janelas_validacao"] == 6
    assert config["classes_modelo"] == list(range(1, 7))
    assert config["parametros"]["random_state"] == 42
