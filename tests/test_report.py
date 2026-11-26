import hashlib
import json

import pytest

from har.data import HaptError
from har.report import load_report_inputs


def test_relatorio_confere_a_selecao_e_o_caso_de_erro(tmp_path):
    test_dir = tmp_path / "teste"
    replay_dir = tmp_path / "replay"
    test_dir.mkdir()
    replay_dir.mkdir()
    selection_path = tmp_path / "selecao.json"
    selection = {
        "candidatos": {"cnn1d": "cnn"},
        "modelo_demonstracao": "cnn1d",
        "particoes": {"teste": [4]},
        "teste": {"janelas_esperadas": 2},
    }
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    digest = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    test = {
        "selecao_sha256": digest, "resultados": [{"modelo": "cnn1d", "execucao": "cnn"}],
        "execucao_demonstracao": "cnn", "participantes": [4], "window_ids": ["a", "b"], "janelas": 2,
    }
    replay = {"selecao_sha256": digest, "execucao": "cnn", "exemplo_erro": {"window_id": "b"}}
    (test_dir / "resumo.json").write_text(json.dumps(test), encoding="utf-8")
    (test_dir / "analise_erros.json").write_text(
        json.dumps({"cnn": {"exemplo_erro": replay["exemplo_erro"]}}), encoding="utf-8",
    )
    replay_path = replay_dir / "resumo.json"
    replay_path.write_text(json.dumps(replay), encoding="utf-8")
    assert load_report_inputs(tmp_path, selection_path).test == test

    replay_path.write_text(json.dumps({**replay, "selecao_sha256": "outro-hash"}), encoding="utf-8")
    with pytest.raises(HaptError, match="seleção congelada"):
        load_report_inputs(tmp_path, selection_path)
    replay_path.write_text(json.dumps({**replay, "exemplo_erro": {"window_id": "a"}}), encoding="utf-8")
    with pytest.raises(HaptError, match="caso de erro"):
        load_report_inputs(tmp_path, selection_path)

    later_test = test_dir.rename(tmp_path / "teste_02")
    later_replay = replay_dir.rename(tmp_path / "replay_02")
    (later_replay / "resumo.json").write_text(json.dumps(replay), encoding="utf-8")
    selected = load_report_inputs(tmp_path, selection_path, test_dir=later_test, replay_dir=later_replay)
    assert selected.test == test
    assert selected.replay == replay
