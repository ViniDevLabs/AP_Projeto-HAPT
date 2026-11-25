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
