import numpy as np
import pytest

from har.audit import Annotation
from har.data import HaptError
from har.windows import fit_normalization, normalize_windows, segment_session


@pytest.mark.parametrize(("n_samples", "starts"), [(127, []), (128, [0]), (192, [0, 64])])
def test_grade_inclui_a_ultima_janela_completa(n_samples, starts):
    signal = np.arange(n_samples * 6, dtype=np.float32).reshape(n_samples, 6)
    windows, labels = segment_session(signal, [], 128, 64)
    assert windows.shape == (len(starts), 128, 6)
    assert windows.dtype == np.float32
    assert labels == [(start, "sem_anotacao", None) for start in starts]
    for index, start in enumerate(starts):
        np.testing.assert_array_equal(windows[index], signal[start : start + 128])


def test_rotulo_exige_um_unico_intervalo_inclusive_para_mesma_classe():
    signal = np.zeros((512, 6), dtype=np.float32)
    intervals = [
        Annotation(1, 0, 128, 1),
        Annotation(1, 128, 256, 2),
        Annotation(7, 256, 384, 3),
    ]
    _, labels = segment_session(signal, intervals, 128, 64)
    assert labels == [
        (0, "atividade", 1),
        (64, "mista", None),
        (128, "atividade", 1),
        (192, "mista", None),
        (256, "transicao", 7),
        (320, "mista", None),
        (384, "sem_anotacao", None),
    ]


def test_rejeita_intervalo_fora_da_sessao():
    signal = np.zeros((128, 6), dtype=np.float32)
    with pytest.raises(HaptError, match="linha 4"):
        segment_session(signal, [Annotation(1, 0, 129, 4)], 128, 64)


def test_normalizacao_preserva_parametros_do_treino_na_validacao():
    train = np.array([[[1, 3, 0, 1, 3, 7], [5, 3, 2, 3, 7, 7]]], dtype=np.float32)
    validation = train + 12
    mean, scale = fit_normalization(train)
    result_train = normalize_windows(train, mean, scale)
    result_validation = normalize_windows(validation, mean, scale)

    assert mean.dtype == scale.dtype == np.float64
    assert result_train.dtype == result_validation.dtype == np.float32
    np.testing.assert_array_equal(mean, [3, 3, 1, 2, 5, 7])
    np.testing.assert_array_equal(scale, [2, 1, 1, 1, 2, 1])
    np.testing.assert_allclose(result_train.mean(axis=(0, 1)), 0)
    np.testing.assert_allclose(result_validation.mean(axis=(0, 1)), 12 / scale)
