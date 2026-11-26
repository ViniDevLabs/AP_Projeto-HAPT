import numpy as np
import pytest

pytest.importorskip("torch")

from har.audit import Annotation
from har.replay import build_timeline


def test_faixas_retroativas_e_duracao_usam_o_mesmo_dominio():
    intervals = [
        Annotation(5, 0, 5, 1),
        Annotation(7, 5, 7, 2),
        Annotation(4, 7, 11, 3),
        Annotation(6, 12, 14, 4),
    ]
    timeline = build_timeline(
        14, intervals, np.array([4, 6, 8, 10, 12, 14]), np.array([5, 5, 4, 6, 6, 6]), hop=2, frequency=1,
    )
    np.testing.assert_array_equal(timeline.assigned, [0, 0, 5, 5, 5, 5, 4, 4, 6, 6, 6, 6, 6, 6])
    assert timeline.counts["atividade"] == 11
    assert timeline.counts["atividade_coberta"] == 9
    assert timeline.counts["sem_anotacao"] == 1
    assert timeline.counts["trocas_indevidas"] == 1 and timeline.counts["tempo_trocas"] == 2
    sitting = timeline.durations[3]
    assert sitting["real_segundos"] == 4 and sitting["prevista_segundos"] == 1
    assert sitting["diferenca_segundos"] == -3 and sitting["erro_absoluto_segundos"] == 3
    assert sum(row["real_segundos"] for row in timeline.durations) == 9
    assert sum(row["prevista_segundos"] for row in timeline.durations) == 9
    assert len(timeline.events) == 1
    event = timeline.events[0]
    assert (event["from_activity_id"], event["to_activity_id"]) == (5, 4)
    assert event["status"] == "reconhecida" and event["atraso_segundos"] == 1


def test_eventos_antecipados_e_sem_acerto_sao_exclusivos_com_fim_exclusivo():
    intervals = [Annotation(label, index * 4, (index + 1) * 4, index + 1) for index, label in enumerate([1, 2, 3, 4])]
    timeline = build_timeline(
        16, intervals, np.arange(2, 17, 2), np.array([2, 4, 4, 4, 4, 3, 3, 4]), hop=2, frequency=1,
    )
    assert [event["status"] for event in timeline.events] == ["antecipada", "sem_acerto", "antecipada"]
    assert all(event["atraso_segundos"] is None for event in timeline.events)
