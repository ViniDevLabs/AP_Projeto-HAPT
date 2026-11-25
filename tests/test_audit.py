import csv
import json

import pytest

from har.audit import audit_dataset
from har.data import HaptDataset, HaptError


@pytest.fixture
def archive_tree(tmp_path):
    root = tmp_path / "hapt"
    for name in ("RawData", "Train", "Test"):
        (root / name).mkdir(parents=True)
    (root / "README.txt").write_text("HAPT\nVersion 2.1\n", encoding="utf-8")
    (root / "features.txt").write_text("1 var1\n2 var2\n", encoding="utf-8")
    (root / "activity_labels.txt").write_text(
        "".join(f"{label} atividade_{label}\n" for label in range(1, 13)), encoding="utf-8"
    )
    (root / "RawData/labels.txt").write_text("1 1 5 1 4\n2 2 1 1 4\n3 3 2 1 4\n", encoding="utf-8")
    for person in range(1, 4):
        for sensor in ("acc", "gyro"):
            signal = root / "RawData" / f"{sensor}_exp{person:02d}_user{person:02d}.txt"
            signal.write_text("1 0 0\n1 0.1 0\n1 0.2 0\n1 0.1 0\n", encoding="utf-8")
    for name, text in {
        "Train/y_train.txt": "5\n1\n",
        "Train/subject_id_train.txt": "1\n2\n",
        "Test/y_test.txt": "2\n",
        "Test/subject_id_test.txt": "3\n",
    }.items():
        (root / name).write_text(text, encoding="utf-8")

    protocol = {
        "dados": {"versao": "2.1", "id_uci": 341, "url": "https://exemplo.invalid/hapt.zip", "sha256": "0" * 64},
        "particoes": {"treino": [1], "validacao": [2], "teste": [3]},
        "sinais": {"frequencia_hz": 50, "unidade_acelerometro": "g", "unidade_giroscopio": "rad/s"},
        "anotacoes": {"origem_indice": 1, "fim_inclusivo": True},
        "contagens": {
            "experimentos": 3,
            "amostras_brutas": 12,
            "anotacoes": 3,
            "atributos_tabulares": 2,
            "registros_desenvolvimento": 2,
            "registros_teste": 1,
            "registros_seis_atividades": 3,
        },
    }
    return HaptDataset(root, "cache"), protocol, tmp_path / "outputs"


def test_auditoria_produz_manifestos_e_figura(archive_tree):
    base, protocol, output = archive_tree
    summary = audit_dataset(base, protocol, output)
    with (output / "dados/sessoes.csv").open(encoding="utf-8", newline="") as file:
        sessions = list(csv.DictReader(file))
    assert [row["split"] for row in sessions] == ["treino", "validacao", "teste"]
    assert sum(int(row["n_samples"]) for row in sessions) == 12
    assert sessions[0]["acc_path"] == "RawData/acc_exp01_user01.txt"
    partitions = json.loads((output / "dados/particoes.json").read_text(encoding="utf-8"))
    assert partitions == protocol["particoes"]
    report = json.loads((output / "dados/auditoria.json").read_text(encoding="utf-8"))
    assert report["tabular"]["registros"] == 3
    assert report["intervalos_anotados"] == 3
    assert (output / summary["figura_sessao_treino"]).is_file()


def test_rejeita_particoes_com_pessoa_repetida(archive_tree):
    base, protocol, output = archive_tree
    protocol["particoes"]["validacao"] = [1]
    with pytest.raises(HaptError, match="mais de uma partição"):
        audit_dataset(base, protocol, output)
    assert not output.exists()


def test_rejeita_pessoas_diferentes_no_teste_oficial(archive_tree):
    base, protocol, output = archive_tree
    protocol["particoes"]["validacao"] = [3]
    protocol["particoes"]["teste"] = [2]
    with pytest.raises(HaptError, match="teste oficial"):
        audit_dataset(base, protocol, output)


def test_rejeita_diferenca_de_tamanho_entre_sensores(archive_tree):
    base, protocol, output = archive_tree
    path = base.root / "RawData/gyro_exp01_user01.txt"
    path.write_text("1 0 0\n", encoding="utf-8")
    with pytest.raises(HaptError, match="Número de amostras divergente no experimento 1, pessoa 1"):
        audit_dataset(base, protocol, output)
    assert not output.exists()


def test_rejeita_sinal_nao_finito(archive_tree):
    base, protocol, output = archive_tree
    path = base.root / "RawData/acc_exp01_user01.txt"
    path.write_text("nan 0 0\n" + "1 0 0\n" * 3, encoding="utf-8")
    with pytest.raises(HaptError, match="não finitos em .*acc_exp01_user01"):
        audit_dataset(base, protocol, output)


def test_rejeita_fim_de_anotacao_fora_do_sinal(archive_tree):
    base, protocol, output = archive_tree
    path = base.root / "RawData/labels.txt"
    labels = path.read_text(encoding="utf-8")
    path.write_text(labels.replace("1 1 5 1 4", "1 1 5 1 5"), encoding="utf-8")
    with pytest.raises(HaptError, match="Anotação excede os sinais no experimento 1, pessoa 1, linha 1"):
        audit_dataset(base, protocol, output)
