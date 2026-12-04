import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from har import train_torch
from har.data import HaptError
from har.evaluate import metrics_from_csv, write_predictions
from har.models import CNN1D, build_network
from har.windows import ACTIVITY_IDS, PreparedSplit, WindowRow


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize(("name", "architecture", "parameters"), [
    ("cnn1d", {}, 12070),
    ("lstm", {"largura_oculta": 64}, 18822),
    ("bilstm", {"largura_oculta": 64}, 37638),
    ("gru", {"largura_oculta": 64}, 14214),
    ("transformer", {"d_model": 32, "cabecas": 4, "dim_feedforward": 64}, 8966),
])
def test_rede_produz_seis_logits_e_gradientes(name, architecture, parameters, batch_size):
    model = build_network(name, 128, architecture)
    windows = torch.randn(batch_size, 128, 6)
    logits = model(windows)
    assert logits.shape == (batch_size, 6)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.arange(batch_size)).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == parameters


def test_bilstm_classifica_com_os_estados_finais_das_duas_direcoes():
    torch.manual_seed(0)
    model = build_network("bilstm", 128, {"largura_oculta": 64}).eval()
    head = model.classifier[1]
    assert model.recurrent.bidirectional
    assert head.in_features == 128
    windows = torch.randn(3, 128, 6)
    outputs, (hidden, _) = model.recurrent(windows)
    torch.testing.assert_close(hidden[-2], outputs[:, -1, :64])
    torch.testing.assert_close(hidden[-1], outputs[:, 0, 64:])
    torch.testing.assert_close(model(windows), head(torch.cat((hidden[-2], hidden[-1]), dim=1)))


def test_transformer_registra_a_posicao_senoidal_como_buffer():
    architecture = {"d_model": 32, "cabecas": 4, "dim_feedforward": 64}
    model = build_network("transformer", 128, architecture)
    positions = dict(model.named_buffers())["positions"]
    assert positions.shape == (128, 32)
    assert not positions.requires_grad
    torch.testing.assert_close(positions[0, 0::2], torch.zeros(16))
    torch.testing.assert_close(positions[0, 1::2], torch.ones(16))
    torch.testing.assert_close(positions[1, 0], torch.tensor(1.0).sin())
    with pytest.raises(HaptError, match="divisível"):
        build_network("transformer", 128, {**architecture, "cabecas": 3})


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
