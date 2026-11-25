import numpy as np
import pytest

from har.evaluate import classification_metrics, metrics_from_csv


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
