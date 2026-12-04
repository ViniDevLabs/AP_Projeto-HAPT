import json

import numpy as np
import pytest

pytest.importorskip("torch")

from har import selection
from har.data import HaptError, file_sha256
from har.evaluate import metrics_from_csv, write_predictions
from har.windows import ACTIVITY_IDS, PreparedSplit, WindowRow


def test_ranking_de_validacao_aplica_os_tres_desempates():
    scores = {
        "maior_f1": (0.9142, 0.80, 1.0),
        "menor_mcc": (0.9124, 0.90, 0.1),
        "maior_p95": (0.9123, 0.91, 0.8),
        "b": (0.9123, 0.91, 0.5),
        "a": (0.9121, 0.91, 0.5),
    }
    executions = {
        name: {"metricas_validacao": {"f1_macro": f1, "mcc": mcc}}
        for name, (f1, mcc, _) in scores.items()
    }
    latency = {name: {"p95_ms": p95} for name, (_, _, p95) in scores.items()}
    assert selection._rank(executions, latency) == ["maior_f1", "a", "b", "maior_p95", "menor_mcc"]


def test_congela_validacao_reutiliza_selecao_e_detecta_checkpoint_alterado(tmp_path, monkeypatch):
    labels = np.array(ACTIVITY_IDS)
    rows = [
        WindowRow(index, f"val_{index}", 2, 2, "validacao", index * 64, index * 64 + 128, "atividade", label)
        for index, label in enumerate(ACTIVITY_IDS)
    ]
    validation = PreparedSplit(np.zeros((len(rows), 128, 6), dtype=np.float32), rows)
    test_rows = [
        WindowRow(index, f"teste_{index}", 3, 3, "teste", index * 64, index * 64 + 128, "atividade", label)
        for index, label in enumerate(ACTIVITY_IDS * 2)
    ]
    test_split = PreparedSplit(np.zeros((len(test_rows), 128, 6), dtype=np.float32), test_rows)
    hashes = {
        f"janelas/{split}.{extension}": f"{split}-{extension}"
        for split in ("treino", "validacao")
        for extension in ("npz", "csv")
    }
    preparation = {
        "protocolo_preparo_sha256": "preparo-sintetico",
        "arquivos_sha256": {**hashes, "normalizacao.npz": "normalizacao-sintetica"},
        "particoes": {"teste": {"por_status": {"atividade": 12}}},
    }
    protocol = {"particoes": {"treino": [1], "validacao": [2], "teste": [3]}}

    loaded_partitions = []

    def load(output, protocol, splits, *, frozen_hashes=None):
        loaded_partitions.extend(splits)
        if splits == ("teste",):
            assert frozen_hashes == preparation["arquivos_sha256"]
            return {"teste": test_split}, preparation
        assert splits == ("validacao",) and frozen_hashes is None
        return {"validacao": validation}, preparation

    benchmark_calls = []

    def benchmark(output, runs, windows, ids, mean, scale):
        benchmark_calls.append(ids)
        assert ids == [row.window_id for row in rows]
        return (
            {"por_execucao": {name: {"mediana_ms": 1.0, "p95_ms": 1.2} for name in runs}},
            [(name, ids[0], 1.0) for name in runs],
        )

    monkeypatch.setattr(selection, "load_prepared_splits", load)
    monkeypatch.setattr(selection, "load_normalization", lambda output, summary: (np.zeros(6), np.ones(6)))
    monkeypatch.setattr(selection, "benchmark_cpu", benchmark)

    for family, identifier in zip(selection.FAMILIES, selection.REFERENCE_RUNS, strict=True):
        run = tmp_path / "execucoes" / identifier
        run.mkdir(parents=True)
        artifact = run / ("modelo.joblib" if family == "rf" else "modelo.pt")
        artifact.write_text(identifier, encoding="utf-8")
        used_files = hashes if family == "rf" else preparation["arquivos_sha256"]
        config = {
            "modelo": family,
            "classes_modelo": list(ACTIVITY_IDS),
            "janelas_validacao": len(labels),
            "protocolo_preparo_sha256": preparation["protocolo_preparo_sha256"],
            "arquivos_preparo_sha256": used_files,
            "modelo_sha256": file_sha256(artifact),
        }
        (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
        predictions = run / "validacao_predicoes.csv"
        write_predictions(predictions, rows, labels, labels if family == "gru" else labels[::-1])
        (run / "validacao_metricas.json").write_text(json.dumps(metrics_from_csv(predictions)), encoding="utf-8")

    path, frozen = selection.freeze_candidates(protocol, tmp_path, "protocolo-sintetico")
    assert frozen["modelo_demonstracao"] == "gru"
    assert frozen["candidatos"]["gru"] == "gru_base_seed42"
    assert len(frozen["candidatos"]) == len(selection.FAMILIES)
    assert frozen["teste"]["janelas_esperadas"] == 12
    csv_path = tmp_path / frozen["benchmark_cpu"]["csv"]
    assert file_sha256(csv_path) == frozen["benchmark_cpu"]["csv_sha256"]
    assert selection.freeze_candidates(protocol, tmp_path, "protocolo-sintetico") == (path, frozen)
    assert len(benchmark_calls) == 1
    assert "teste" not in loaded_partitions
    test_inputs = selection.load_frozen_test(protocol, tmp_path, path, "protocolo-sintetico")
    assert test_inputs.prepared is test_split
    assert test_inputs.sha256 == file_sha256(path)
    assert loaded_partitions.count("teste") == 1

    candidate = frozen["execucoes"]["gru_base_seed42"]
    (tmp_path / candidate["artefato"]).write_text("outros pesos", encoding="utf-8")
    original_selection = path.read_bytes()
    with pytest.raises(HaptError, match="SHA-256 congelado"):
        selection.load_frozen_test(protocol, tmp_path, path, "protocolo-sintetico")
    assert loaded_partitions.count("teste") == 1
    with pytest.raises(HaptError, match="SHA-256 do modelo"):
        selection.freeze_candidates(protocol, tmp_path, "protocolo-sintetico")
    assert path.read_bytes() == original_selection
