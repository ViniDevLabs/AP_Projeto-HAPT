import numpy as np
import pytest

from har.data import HaptError
from har.evaluate import (
    classification_metrics,
    compare_validation_predictions,
    describe_errors,
    metrics_from_csv,
)
from har.windows import WindowRow


def test_classificacao_perfeita_contabiliza_as_seis_classes():
    truth = list(range(1, 7))
    result = classification_metrics(truth, truth)
    assert result["f1_macro"] == result["mcc"] == result["acuracia"] == 1.0
    np.testing.assert_array_equal(result["matriz_confusao"], np.eye(6, dtype=int))
    assert all(row["suporte"] == 1 for row in result["por_classe"].values())


def test_previsao_constante_regenera_metricas_do_csv(tmp_path):
    path = tmp_path / "validacao_predicoes.csv"
    path.write_text("y_true,y_pred\n" + "".join(f"{label},1\n" for label in range(1, 7)), encoding="utf-8")
    result = metrics_from_csv(path)
    assert result["mcc"] == 0
    assert result["f1_macro"] == pytest.approx(1 / 21)
    assert result["acuracia"] == pytest.approx(1 / 6)
    assert np.sum(result["matriz_confusao"]) == result["janelas"] == 6


def test_compara_os_rotulos_e_as_predicoes_por_id(tmp_path):
    rf, cnn = tmp_path / "rf.csv", tmp_path / "cnn.csv"
    header = "window_id,y_true,y_pred\n"
    rf.write_text(header + "a,1,1\nb,2,2\n", encoding="utf-8")
    cnn.write_text(header + "b,2,1\na,1,1\n", encoding="utf-8")
    reference, candidate = compare_validation_predictions(rf, cnn)
    assert reference["acuracia"] == 1
    assert candidate["acuracia"] == 0.5

    for rows, message in (
        ("a,1,1\na,1,2\n", "duplicado"),
        ("a,1,1\nc,2,2\n", "mesmos IDs"),
        ("a,2,2\nb,1,1\n", "rótulos de validação divergem"),
    ):
        cnn.write_text(header + rows, encoding="utf-8")
        with pytest.raises(HaptError, match=message):
            compare_validation_predictions(rf, cnn)


def test_analise_de_erros_conta_as_pessoas_e_preserva_a_janela_do_exemplo():
    rows = [
        WindowRow(index, f"teste_{index}", person, index, "teste", 64, 192, "atividade", label)
        for index, (person, label) in enumerate([(2, 4), (4, 4), (4, 5), (9, 1)])
    ]
    errors = describe_errors(rows, [4, 4, 5, 1], [5, 5, 4, 1])
    assert errors["total_erros"] == 3
    assert errors["pares"][0] == {
        "y_true": 4, "y_pred": 5, "janelas": 2, "fracao_dos_erros": 2 / 3, "por_pessoa": {2: 1, 4: 1},
    }
    assert errors["exemplo_erro"]["window_id"] == "teste_0"
    assert errors["exemplo_erro"]["stop_sample"] == 192
