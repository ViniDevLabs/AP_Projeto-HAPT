# Reconhecimento de atividades humanas no HAPT

O projeto compara modelos para identificar seis atividades em gravações de acelerômetro e giroscópio do HAPT. A divisão por participante reserva pessoas distintas para treino, validação e teste.

## Ambiente

Na raiz do repositório, use `uv` com Python 3.14. O `uv.lock` fixa as versões para Linux x86-64. Escolha o perfil que corresponde ao dispositivo.

### CUDA

```bash
nvidia-smi
uv sync --locked --extra cuda --python 3.14
uv run --locked --extra cuda python scripts/verificar_gpu.py
```

O perfil CUDA foi conferido com PyTorch 2.15.0 para CUDA 13.2 e a RTX 3050 de 6 GB com driver 620.70.06. A verificação executa uma convolução temporal e sua retropropagação com AMP, seguindo a ideia do script da Unidade 1. Execute-a em um terminal com acesso à GPU. [PyTorch no uv](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Pacotes PyTorch para CUDA 13.2](https://download.pytorch.org/whl/cu132/torch/)

### CPU

```bash
uv sync --locked --extra cpu --python 3.14
uv run --locked --extra cpu python -c "import torch; print((torch.eye(2) @ torch.eye(2)).tolist())"
```

O perfil CPU foi conferido com PyTorch 2.15.0 e uma multiplicação de matrizes. Os dois perfis usam NumPy 2.5.5 e scikit-learn 1.9.1. Para trocar de perfil, execute o `uv sync` correspondente.

## Dados e saídas

O projeto usa o HAPT v2.1, UCI ID 341. O cache local fica em `data/` e as saídas geradas em `outputs/`. O [guia de dados](docs/dados.md), acrescentado na etapa de auditoria, documenta a obtenção da base e a leitura dos resultados. [HAPT na UCI](https://doi.org/10.24432/C54G7M)

## Janelas e Random Forest

Com a base extraída, execute na raiz do repositório.

```bash
uv run --locked python -m har.cli preparar
uv run --locked python -m har.cli treinar --modelo rf --variante base --semente 42
uv run --locked pytest -q
```

`preparar` gera janelas de 128 × 6 com avanço de 64 amostras. Os parâmetros de normalização ficam junto aos manifestos das partições. O [guia de dados](docs/dados.md#preparo-das-janelas) descreve os formatos e as contagens.

O Random Forest usa 30 atributos de cada janela bruta, com média, desvio-padrão populacional, mínimo, máximo e RMS por canal. O modelo usa 200 árvores, folha mínima de dois exemplos e semente 42. A execução de referência ajustou as árvores em CPU com 5.771 janelas de treino e mediu as 1.365 janelas de quatro pessoas na validação.

| Métrica de validação | Resultado |
|---|---:|
| F1 macro | 0,8788 |
| MCC multiclasse | 0,8687 |
| Acurácia | 88,86% |

Caminhada teve recall de 60,44%. A confusão mais frequente foi prever subida de escadas em 65 janelas anotadas como caminhada. Essa classe merece atenção na comparação com as redes temporais.

A execução inicial grava `modelo.joblib`, `config.json`, `validacao_predicoes.csv` e `validacao_metricas.json` em `outputs/execucoes/rf_base_seed42/`. A recarga confere as predições do modelo salvo e o avaliador calcula as métricas a partir do CSV. Uma repetição da mesma semente cria outro diretório. O comando usa os arquivos preparados de treino e validação. O teste oficial fica reservado para a avaliação final.

## CNN 1D em CUDA

Após preparar as janelas e treinar o Random Forest, execute na raiz do repositório.

```bash
uv run --locked --extra cuda python -m har.cli treinar --modelo cnn1d --variante base --semente 42 --dispositivo cuda
uv run --locked --extra cuda pytest -q
```

A CNN recebe os 128 instantes de acelerômetro e giroscópio, com três eixos por sensor. Cada canal é normalizado pelas estatísticas das janelas elegíveis de treino. As duas convoluções aprendem padrões locais, como variações de aceleração durante uma passada. A média temporal agrega os filtros da janela e a camada final produz seis logits. A rede tem 12.070 parâmetros treináveis.

O treino usa Adam, lote 64, taxa de aprendizado 0,001, `weight_decay` 0,0001 e semente 42. A parada antecipada acompanha o F1 macro de validação por até 40 épocas. Depois da primeira época, um novo checkpoint exige ganho de pelo menos 0,0001 sobre o último checkpoint aceito. Sete épocas consecutivas sem esse ganho encerram o treino.

A execução na RTX 3050 de 6 GB com CUDA 13.2 ajustou a rede em 5.771 janelas. As 13 épocas levaram 5,91 s no total, incluindo as avaliações de validação. O checkpoint da época 6 reproduziu as previsões dessa época após a recarga. Seu F1 macro foi de 0,9533 no treino e 0,9124 na validação. Uma repetição do treino usando apenas os arquivos de treino e validação produziu as mesmas previsões.

| Métrica de validação | Random Forest | CNN 1D | Diferença |
|---|---:|---:|---:|
| F1 macro | 0,8788 | 0,9124 | +0,0336 |
| MCC multiclasse | 0,8687 | 0,8995 | +0,0308 |
| Acurácia | 88,86% | 91,50% | +2,64 p.p. |

A comparação usa os mesmos 1.365 IDs e rótulos dos participantes 14, 17, 22 e 30. O recall de caminhada subiu de 60,44% para 74,22%. A confusão mais frequente continuou sendo caminhada prevista como subida de escadas, com 58 casos na CNN e 65 no RF. Para a classe em pé, o recall foi de 98,86% no RF e 92,05% na CNN. São resultados da validação com uma semente. O teste oficial fica reservado para os candidatos congelados.

A saída da CNN fica em `outputs/execucoes/cnn1d_base_seed42/`. `config.json` registra hiperparâmetros, ambiente, hashes e a época escolhida. `modelo.pt` guarda os pesos restaurados. `historico.csv` e `curvas.png` mostram as perdas, o F1 macro e o MCC por época. `validacao_predicoes.csv` e `validacao_metricas.json` guardam predições e métricas por classe, com matrizes de confusão. `comparacao_rf.json` registra as duas métricas principais, a acurácia e suas diferenças, recalculadas dos CSVs pareados por ID.

Por padrão, a CNN compara com `rf_base_seed42` para a semente 42. Se usar outra execução compatível do RF, passe seu diretório em `--referencia-rf`. Para reproduzir em CPU, escolha o perfil `--extra cpu` e passe `--dispositivo cpu`.
