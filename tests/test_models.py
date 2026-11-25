import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from har import train_torch
from har.evaluate import metrics_from_csv, write_predictions
from har.models import CNN1D
from har.windows import ACTIVITY_IDS, PreparedSplit, WindowRow


@pytest.mark.parametrize("batch_size", [1, 4])
def test_cnn1d_produz_seis_logits_e_gradientes(batch_size):
    model = CNN1D()
    windows = torch.randn(batch_size, 128, 6)
    logits = model(windows)
    assert logits.shape == (batch_size, 6)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.arange(batch_size)).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == 12070


def test_treino_recarrega_primeiro_checkpoint_apos_paciencia(tmp_path, monkeypatch):
    def make_split(name, subject):
        windows = np.broadcast_to(np.arange(7, dtype=np.float32)[:, None, None], (7, 128, 6)).copy()
        rows = [
            WindowRow(
                index, f"{name}_{index}", subject, subject, name, index * 64, index * 64 + 128,
                "atividade" if index < 6 else "transicao", index + 1,
            )
            for index in range(7)
        ]
        return PreparedSplit(windows, rows)

    data = {"treino": make_split("treino", 1), "validacao": make_split("validacao", 2)}
    file_hashes = {
        f"janelas/{split}.{extension}": f"sintetico-{split}-{extension}"
        for split in data
        for extension in ("npz", "csv")
    }
    preparation = {
        "protocolo_preparo_sha256": "sintetico",
        "arquivos_sha256": {**file_hashes, "normalizacao.npz": "sintetico-normalizacao"},
    }

    def load(output, protocol, splits):
        assert splits == ("treino", "validacao")
        return data, preparation

    mean, scale = np.full(6, 2.0), np.full(6, 4.0)
    monkeypatch.setattr(train_torch, "load_prepared_splits", load)
    monkeypatch.setattr(train_torch, "load_normalization", lambda output, summary: (mean, scale))
    x, y, window_id = train_torch.WindowDataset(data["treino"], "treino", mean, scale)[0]
    assert x.dtype == torch.float32 and torch.all(x == -0.5)
    assert y.dtype == torch.long and y.item() == 0 and window_id == "treino_0"

    rf = tmp_path / "execucoes" / "rf_base_seed42"
    rf.mkdir(parents=True)
    (rf / "config.json").write_text(
        json.dumps({
            "modelo": "rf", "variante": "base", "protocolo_preparo_sha256": "sintetico",
            "arquivos_preparo_sha256": file_hashes,
        }),
        encoding="utf-8",
    )
    labels = np.array(ACTIVITY_IDS)
    write_predictions(rf / "validacao_predicoes.csv", data["validacao"].rows[:6], labels, labels)

    # Com taxa zero, o F1 de validação fica estável e a paciência determina a parada.
    protocol = {"redes": {"treino": {
        "tamanho_lote": 4, "epocas_maximas": 10, "taxa_aprendizado": 0.0, "weight_decay": 0.0,
        "paciencia": 2, "ganho_minimo_f1_macro": 0.0001,
    }}}
    run, metrics = train_torch.train_cnn1d(protocol, tmp_path, device_name="cpu")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["motivo_encerramento"] == "parada_antecipada"
    assert config["melhor_epoca"] == 1 and config["epocas_executadas"] == 3
    assert config["janelas_treino"] == config["janelas_validacao"] == 6
    assert metrics == metrics_from_csv(run / "validacao_predicoes.csv")
    with (run / "historico.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    assert [row["checkpoint_aceito"] for row in history] == ["True", "False", "False"]
    model = CNN1D()
    model.load_state_dict(torch.load(run / "modelo.pt", map_location="cpu", weights_only=True))
    assert (run / "curvas.png").is_file()
    comparison = json.loads((run / "comparacao_rf.json").read_text(encoding="utf-8"))
    assert comparison["janelas_validacao"] == 6
    assert comparison["rf"]["f1_macro"] == 1
    assert comparison["cnn1d"]["f1_macro"] == metrics["f1_macro"]
