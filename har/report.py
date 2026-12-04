"""Relatório produzido a partir das saídas congeladas do HAPT."""

import csv
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from filelock import FileLock

from har.audit import BASIC_ACTIVITIES
from har.data import HaptError

MODEL_NAMES = {
    "rf": "Random Forest", "cnn1d": "CNN 1D", "lstm": "LSTM", "bilstm": "BiLSTM", "gru": "GRU",
    "transformer": "Transformer",
}


@dataclass(frozen=True)
class ReportInputs:
    selection: dict
    test: dict
    replay: dict
    errors: dict


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_report_inputs(
    output: Path, selection_path: Path, *, test_dir: Path | None = None, replay_dir: Path | None = None,
) -> ReportInputs:
    test_dir = test_dir if test_dir is not None else output / "teste"
    replay_dir = replay_dir if replay_dir is not None else output / "replay"
    raw_selection = selection_path.read_bytes()
    selection = json.loads(raw_selection)
    test = json.loads((test_dir / "resumo.json").read_bytes())
    replay = json.loads((replay_dir / "resumo.json").read_bytes())
    sha256 = hashlib.sha256(raw_selection).hexdigest()
    if test["selecao_sha256"] != sha256 or replay["selecao_sha256"] != sha256:
        raise HaptError("Os resultados do teste e da reprodução precisam corresponder à seleção congelada.")

    candidates = selection["candidatos"]
    demo = candidates[selection["modelo_demonstracao"]]
    if (
        {row["modelo"]: row["execucao"] for row in test["resultados"]} != candidates
        or len(test["resultados"]) != len(candidates)
        or test["execucao_demonstracao"] != demo
        or replay["execucao"] != demo
        or test["participantes"] != sorted(selection["particoes"]["teste"])
        or len(test["window_ids"]) != test["janelas"]
        or len(set(test["window_ids"])) != test["janelas"]
        or test["janelas"] != selection["teste"]["janelas_esperadas"]
    ):
        raise HaptError("Os candidatos, participantes ou janelas reportados divergem da seleção.")

    errors = json.loads((test_dir / "analise_erros.json").read_bytes())
    if errors[demo]["exemplo_erro"] != replay["exemplo_erro"]:
        raise HaptError("O caso de erro da reprodução diverge da análise do teste.")
    return ReportInputs(selection, test, replay, errors)


def _decimal(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _comparison(rows: list[dict]) -> str:
    lines = [
        "| Modelo | F1 macro validação | F1 macro teste | MCC teste | Acurácia teste | Δ F1 vs. RF | Mediana CPU (ms) | p95 CPU (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        delta = f"{row['delta_f1_teste_rf']:+.4f}".replace(".", ",") if row["modelo"] != "rf" else "—"
        lines.append(
            f"| {MODEL_NAMES[row['modelo']]} | {_decimal(row['f1_macro_validacao'])}"
            f" | {_decimal(row['f1_macro_teste'])} | {_decimal(row['mcc_teste'])}"
            f" | {_decimal(row['acuracia_teste'] * 100, 2)}% | {delta}"
            f" | {_decimal(row['mediana_ms'], 3)} | {_decimal(row['p95_ms'], 3)} |"
        )
    return "\n".join(lines)


NUMBER_WORDS = {2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito"}


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} e {names[-1]}"


def _error_description(name: str, analysis: dict) -> str:
    if not analysis["pares"]:
        return f"{name} acertou todas as janelas elegíveis do teste."
    pair = analysis["pares"][0]
    truth = BASIC_ACTIVITIES[pair["y_true"] - 1].lower()
    prediction = BASIC_ACTIVITIES[pair["y_pred"] - 1].lower()
    return (
        f"{name} previu {prediction} em {pair['janelas']} janelas anotadas como {truth}. "
        f"Esse foi o par mais frequente entre seus {analysis['total_erros']} erros "
        f"e apareceu em {len(pair['por_pessoa'])} participantes."
    )


def _render(
    inputs: ReportInputs, protocol: Mapping[str, Any], participant_rows: list[dict[str, str]], repo_link: str,
) -> str:
    selection, test, replay = inputs.selection, inputs.test, inputs.replay
    by_id = {row["execucao"]: row for row in test["resultados"]}
    best = by_id[test["ranking_teste"][0]]
    demo_id = test["execucao_demonstracao"]
    demo = by_id[demo_id]
    best_name, demo_name = MODEL_NAMES[best["modelo"]], MODEL_NAMES[demo["modelo"]]
    qualifying = [MODEL_NAMES[row["modelo"]] for row in test["resultados"] if row["atingiu_meta_f1_macro"]]
    target = _decimal(test["meta_f1_macro"], 2)
    goal = (
        f"O F1 macro atingiu a meta de {target} em {', '.join(qualifying)}."
        if qualifying else f"O maior F1 macro ficou abaixo da meta de {target}."
    )
    parts = selection["particoes"]
    training_windows = selection["execucoes"][demo_id]["configuracao"]["janelas_treino"]
    validation_windows = selection["validacao"]["janelas"]
    frequency, length, step = replay["frequencia_hz"], replay["comprimento_janela_amostras"], replay["passo_amostras"]
    timing = test["benchmark_cpu"]
    version = timing.get("versoes", {}).get("python")
    environment = f"Teste oficial e benchmark em CPU executados com **Python {version}**.\n\n" if version else ""
    people = [row for row in participant_rows if row["execucao"] == demo_id]
    if sorted(int(row["subject_id"]) for row in people) != test["participantes"]:
        raise HaptError("A tabela por participante diverge do conjunto de pessoas do teste.")
    lowest = min(people, key=lambda row: float(row["f1_macro"]))
    highest = max(people, key=lambda row: float(row["f1_macro"]))
    failures = _error_description(demo_name, inputs.errors[demo_id])
    if best["execucao"] != demo_id:
        failures += " " + _error_description(best_name, inputs.errors[best["execucao"]])

    error = replay["exemplo_erro"]
    case = ""
    if error is not None:
        truth = BASIC_ACTIVITIES[error["y_true"] - 1].lower()
        prediction = BASIC_ACTIVITIES[error["y_pred"] - 1].lower()
        case = (
            f"A janela `{error['window_id']}` vai de {_decimal(error['start_sample'] / frequency, 2)}"
            f" a {_decimal(error['stop_sample'] / frequency, 2)} s. A atividade anotada é {truth}"
            f" e a previsão emitida ao fim é {prediction}. [Recorte com os seis canais](figuras/caso-erro.png)\n\n"
        )
    example = replay["exemplo_troca"]
    recognized = ""
    if example is not None:
        recognized = (
            f"Na troca ilustrada, a nova atividade começa aos {_decimal(example['start_sample'] / frequency, 2)} s"
            f" e a emissão correta chega aos {_decimal(example['emissao_correta_amostra'] / frequency, 2)} s. "
            f"O atraso desse evento foi {_decimal(example['atraso_segundos'], 2)} s. "
            "[Recorte da troca reconhecida](figuras/troca-bem-acompanhada.png)\n\n"
        )

    families = [row["modelo"] for row in test["resultados"]]
    compared = _join([MODEL_NAMES[family] for family in families])
    count = NUMBER_WORDS.get(len(families), str(len(families)))
    recurrent = [MODEL_NAMES[family] for family in ("lstm", "bilstm", "gru") if family in families]
    sequential = (
        f" {_join(recurrent)} percorre{'m' if len(recurrent) > 1 else ''} a sequência e classifica"
        f"{'m' if len(recurrent) > 1 else ''} a partir do estado final da recorrência."
        if recurrent else ""
    )
    bidirectional = (
        " O BiLSTM percorre a janela nos dois sentidos e junta o estado final de cada direção. A decisão continua"
        " emitida no fim da janela, então a direção reversa usa apenas amostras já recebidas."
        if "bilstm" in families else ""
    )
    late_addition = (
        "\n\nO BiLSTM foi incluído depois da primeira avaliação do teste dos outros modelos, com o mesmo protocolo,"
        " a mesma semente e a mesma regra de seleção. Os demais candidatos foram reaproveitados sem novo treino."
        if "bilstm" in families else ""
    )

    demo_session = replay["sessao_demonstracao"]
    latency = f"{_decimal(replay['mediana_atraso_segundos'], 2)} s" if replay["mediana_atraso_segundos"] is not None else "indisponível"
    return f"""# Reconhecimento de atividades humanas no HAPT

O projeto comparou {compared} para classificar seis atividades em gravações de acelerômetro e giroscópio. O maior F1 macro no teste oficial foi **{_decimal(best['f1_macro_teste'])}**, com **{best_name}**, que também obteve MCC de **{_decimal(best['mcc_teste'])}**. {goal}

{environment}## Dados e protocolo

O HAPT v{protocol['dados']['versao']} contém {protocol['contagens']['experimentos']} sessões de 30 voluntários gravadas com um Samsung Galaxy S II na cintura. São três eixos de acelerômetro e três de giroscópio, a {frequency} Hz. Foram usadas janelas de {length} amostras ({_decimal(length / frequency, 2)} s), com avanço de {step} amostras ({_decimal(step / frequency, 2)} s). Uma janela entra na comparação das seis classes se estiver inteira dentro de uma anotação de atividade. [HAPT na UCI](https://doi.org/10.24432/C54G7M)

| Partição | Pessoas | Janelas elegíveis | Uso |
|---|---:|---:|---|
| Treino | {len(parts['treino'])} | {_count(training_windows)} | Ajuste das árvores, dos pesos e da normalização das redes |
| Validação | {len(parts['validacao'])} | {_count(validation_windows)} | Parada antecipada e seleção |
| Teste oficial | {len(parts['teste'])} | {_count(test['janelas'])} | Comparação dos candidatos congelados |

As partições são disjuntas por participante. Essa divisão impede que janelas sobrepostas do mesmo sinal sejam compartilhadas entre treino e avaliação. O teste usa os mesmos IDs e rótulos para os {count} modelos.

## Modelos e métricas

O Random Forest classifica 30 estatísticas por janela, cinco por canal. A CNN 1D aprende filtros locais em duas convoluções temporais.{sequential}{bidirectional} O Transformer projeta os seis canais, soma posições senoidais e usa autoatenção antes da classificação.

As redes usam normalização ajustada no treino, Adam e parada antecipada por F1 macro de validação. F1 macro dá o mesmo peso ao F1 das seis classes. O MCC multiclasse resume a concordância dos rótulos pela matriz de confusão. O modelo da demonstração foi escolhido na validação antes de abrir o teste.{late_addition}

## Resultados no teste oficial

{_comparison(test['resultados'])}

O {demo_name} foi escolhido para a demonstração com F1 macro de {_decimal(demo['f1_macro_validacao'])} na validação. No teste, seu F1 macro foi {_decimal(demo['f1_macro_teste'])} e sua posição foi {test['ranking_teste'].index(demo_id) + 1}ª. A exportação inclui parâmetros treináveis ou número de árvores, tempo de treino e métricas em precisão integral. [Tabela de métricas, custo e tempos](tabela-modelos.csv)

O benchmark inclui o preparo e a obtenção da classe para uma janela por chamada. Foram medidas as mesmas {timing['janelas_medidas']} janelas para cada modelo, com {timing['chamadas_aquecimento']} chamadas de aquecimento e uma thread no {timing['cpu']}. Esses tempos dependem do ambiente de execução.

## Erros e variação entre pessoas

Para cada atividade, a precisão indica a fração de previsões daquela classe que estavam corretas. O recall indica a fração das janelas anotadas daquela classe que o modelo reconheceu. [Precisão, recall, F1 e suporte por atividade e modelo](metricas-por-atividade.csv)

{failures} O F1 macro do {demo_name} variou de {_decimal(float(lowest['f1_macro']))} (pessoa {lowest['subject_id']}) a {_decimal(float(highest['f1_macro']))} (pessoa {highest['subject_id']}).

![Matriz de confusão do modelo da demonstração em contagens e proporções](figuras/matriz-confusao.png)

{case}## Reprodução das sessões

As seções anteriores avaliam cada janela isoladamente. Aqui as decisões são postas em ordem para formar a linha do tempo da gravação. Essa segunda escala mede durações, atrasos nas trocas e trocas indevidas, e mostra quando erros seguidos apagam uma atividade que a métrica por janela trata como poucos erros isolados.

O {demo_name} emitiu {_count(replay['janelas'])} previsões nas {replay['sessoes']} sessões oficiais, incluindo janelas que cruzam transições e trechos sem rótulo. Cada decisão é emitida no fim da janela. A faixa prevista é retrospectiva e cobre os últimos {_decimal(step / frequency, 2)} s até a emissão.

Na atividade anotada, a cobertura foi de {_decimal(replay['cobertura_atividade'] * 100, 1)}%. Houve {replay['trocas_indevidas']} trocas indevidas durante pares de emissões da mesma anotação, à taxa de {_decimal(replay['trocas_indevidas_por_minuto'], 2)} por minuto observado. Das {replay['eventos_elegiveis']} trocas elegíveis, {replay['eventos_reconhecidos']} foram reconhecidas, {replay['eventos_antecipados']} antecipadas e {replay['eventos_sem_acerto']} ficaram sem acerto. A mediana de atraso dos eventos reconhecidos foi {latency}.

![Anotações e previsões na sessão {demo_session['experiment_id']:02d}/{demo_session['subject_id']:02d}](figuras/linha-do-tempo.png)

{recognized}## Reprodutibilidade e alcance

Os comandos do projeto regeneram os resultados a partir da base, do protocolo e dos candidatos congelados. O notebook lê os arquivos da sessão e permite inspecionar os intervalos divergentes e os seis canais. [README]({repo_link}/README.md) · [Notebook]({repo_link}/notebooks/demonstracao_hapt.ipynb)

Os resultados descrevem uma configuração por família nas condições do HAPT, com nove pessoas no teste e o mesmo aparelho posicionado na cintura. Novos aparelhos, posições ou protocolos precisam de avaliação própria.
"""


def export_report(
    protocol: Mapping[str, Any], output: Path, selection_path: Path, protocol_hash: str, destination: Path,
    *, test_dir: Path | None = None, replay_dir: Path | None = None,
) -> Path:
    test_dir = test_dir if test_dir is not None else output / "teste"
    replay_dir = replay_dir if replay_dir is not None else output / "replay"
    inputs = load_report_inputs(output, selection_path, test_dir=test_dir, replay_dir=replay_dir)
    if inputs.selection["proveniencia"]["protocolo_sha256"] != protocol_hash:
        raise HaptError("O protocolo do relatório diverge da seleção congelada.")
    table = test_dir / "tabela_modelos.csv"
    from_summary = [
        {key: str(value) if value is not None else "" for key, value in row.items()}
        for row in inputs.test["resultados"]
    ]
    if read_csv(table) != from_summary:
        raise HaptError("A tabela do teste diverge das métricas do resumo.")

    sources = {
        "tabela-modelos.csv": table,
        "metricas-por-atividade.csv": test_dir / "por_classe.csv",
        "figuras/matriz-confusao.png": test_dir / "matriz_confusao_demonstracao.png",
        "figuras/linha-do-tempo.png": replay_dir / "linha_do_tempo.png",
    }
    if inputs.replay["exemplo_erro"] is not None:
        sources["figuras/caso-erro.png"] = replay_dir / "caso_erro.png"
    if inputs.replay["exemplo_troca"] is not None:
        sources["figuras/troca-bem-acompanhada.png"] = replay_dir / "troca_bem_acompanhada.png"
    repo_root = Path(__file__).resolve().parents[1]
    repo_link = quote(relpath(repo_root, destination.resolve()))
    text = _render(inputs, protocol, read_csv(test_dir / "por_pessoa.csv"), repo_link)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".relatorio-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        (staging / "figuras").mkdir()
        for target, source in sources.items():
            copyfile(source, staging / target)
        (staging / "resultados.md").write_text(text, encoding="utf-8")
        with FileLock(output / ".relatorio.lock"):
            (destination / "figuras").mkdir(parents=True, exist_ok=True)
            for filename in (*sources, "resultados.md"):
                (staging / filename).replace(destination / filename)
    return destination / "resultados.md"
