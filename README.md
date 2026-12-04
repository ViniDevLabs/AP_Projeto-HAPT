# Reconhecimento de atividades humanas no HAPT

O projeto compara Random Forest, CNN 1D, LSTM, LSTM bidirecional (BiLSTM), GRU e Transformer para identificar seis atividades a partir de acelerômetro e giroscópio. A divisão por participante separa treino, validação e teste oficial. A avaliação tem duas escalas. Por janela, cada trecho de 2,56 s recebe uma atividade e o acerto é medido com F1 macro e MCC. Na gravação, as decisões emitidas a cada 1,28 s formam a linha do tempo da sessão, onde se medem durações, atrasos nas trocas e trocas indevidas. A demonstração reproduz gravações do HAPT e permite comparar anotações, previsões e sinais ao longo da sessão.

[Visão geral para começar](docs/visao-geral.md) · [Resultados de referência](docs/resultados.md) · [Guia de dados](docs/dados.md)

## Pré-requisitos

- Linux x86-64, Git para obter o repositório e `uv` disponível no terminal. [Instalação do uv](https://docs.astral.sh/uv/getting-started/installation/)
- Python 3.14. O `uv` pode instalar o interpretador com `uv python install 3.14`.
- Conexão para a primeira sincronização de pacotes e para obter o HAPT quando a base estiver ausente. Reserve espaço para o ambiente, o ZIP, os sinais extraídos e as saídas.
- Para treino em GPU, use uma NVIDIA com driver compatível com CUDA 13.2 e verifique se `nvidia-smi` reconhece o dispositivo. A execução de referência usou uma RTX 3050 de 6 GB.

O `pyproject.toml` declara as dependências e o `uv.lock` fixa as versões. Os comandos a seguir são executados em Bash ou Zsh, na pasta que contém `pyproject.toml`.

| Biblioteca                           | Versão fixada              | Uso                                                                 |
| ------------------------------------ | -------------------------- | ------------------------------------------------------------------- |
| NumPy                                | 2.5.5                      | Leitura, janelamento e normalização dos sinais                      |
| scikit-learn                         | 1.9.1                      | Random Forest e métricas, incluindo F1 macro e MCC                  |
| PyTorch                              | 2.15.0+cpu ou 2.15.0+cu132 | Treino, recarga e inferência das redes                              |
| Joblib                               | 1.6.0                      | Persistência do Random Forest                                       |
| Matplotlib                           | 3.11.2                     | Figuras de auditoria, treino, teste e reprodução                    |
| FileLock e threadpoolctl             | 4.2.4 e 3.8.0              | Escrita coordenada dos artefatos e controle de threads do benchmark |
| Jupyter Notebook, nbconvert e pytest | 7.6.5, 7.17.2 e 9.2.0      | Demonstração, execução do notebook e testes                         |

## Executar o projeto

### 1. Sincronizar o ambiente

Escolha `cpu` para executar tudo em CPU ou `cuda` para treinar as redes em GPU. O Random Forest, a avaliação oficial, a reprodução e os benchmarks usam CPU nos dois perfis.

```bash
uv --version
perfil_torch=cpu
uv sync --locked --extra "$perfil_torch" --python 3.14
uv run --locked --extra "$perfil_torch" python -c 'import sys, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda)'
```

Para usar GPU, defina `perfil_torch=cuda` antes de sincronizar. Nesse perfil, rode também `uv run --locked --extra "$perfil_torch" python scripts/verificar_gpu.py` para verificar uma convolução e sua retropropagação no dispositivo. Mantenha o mesmo `--extra "$perfil_torch"` em todos os comandos da sequência. Se abrir outro terminal, defina a variável novamente. [Sincronização de ambientes](https://docs.astral.sh/uv/concepts/projects/sync/) · [PyTorch no uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

### 2. Obter, auditar e preparar o HAPT

```bash
uv run --locked --extra "$perfil_torch" python -m har.cli obter-dados
uv run --locked --extra "$perfil_torch" python -m har.cli auditar
uv run --locked --extra "$perfil_torch" python -m har.cli preparar
```

`obter-dados` reaproveita uma extração ou um ZIP local. Quando ambos estiverem ausentes, baixa o HAPT v2.1 da UCI, confere o SHA-256 e extrai a base para `data/hapt/`. Se a base já estiver extraída em outro lugar, passe `--data-root '/caminho/para/HAPT'` **antes** de cada subcomando que lê os sinais brutos (`obter-dados`, `auditar`, `preparar` e `reproduzir`).

A auditoria deve encontrar **61 sessões**, **1.122.772 amostras** e **1.214 intervalos anotados**. O preparo gera janelas de 128 instantes × 6 canais, com avanço de 64 amostras a 50 Hz.

| Partição      | Participantes | Janelas elegíveis |
| ------------- | ------------: | ----------------: |
| Treino        |            17 |             5.771 |
| Validação     |             4 |             1.365 |
| Teste oficial |             9 |             2.877 |

O preparo salva médias e escalas calculadas nas janelas elegíveis de treino. Veja as convenções de índice, categorias de janela e arquivos no [guia de dados](docs/dados.md).

### 3. Treinar o Random Forest e as redes

```bash
(
  set -e
  uv run --locked --extra "$perfil_torch" python -m har.cli treinar --modelo rf --semente 42
  for modelo in cnn1d lstm bilstm gru transformer; do
    uv run --locked --extra "$perfil_torch" python -m har.cli treinar \
      --modelo "$modelo" --semente 42 --dispositivo "$perfil_torch"
  done
)
```

Treine o RF primeiro. As redes comparam suas previsões de validação com o RF da mesma semente e do mesmo preparo. O RF usa 200 árvores e 30 atributos por janela. No protocolo padrão, as redes treinam com Adam, lote 64, até 40 épocas e parada após sete épocas sem ganho de pelo menos 0,0001 no F1 macro. Cada rede guarda o melhor checkpoint aceito pela regra.

Confira os seis diretórios em `outputs/execucoes/`. Cada execução guarda configuração, artefato, predições e métricas de validação. As redes guardam também `historico.csv` e `curvas.png`.

### 4. Congelar a seleção pela validação

```bash
uv run --locked --extra "$perfil_torch" python -m har.cli congelar
```

O comando lê as seis execuções `*_base_seed42` e grava `outputs/selecao.json` e `outputs/validacao_latencia_cpu.csv`. A escolha usa F1 macro arredondado a três casas, seguido de MCC em precisão integral, menor p95 em CPU e ordem do identificador. O arquivo registra um candidato por família, o modelo da demonstração e os hashes dos dados e artefatos.

### 5. Avaliar o teste oficial e reproduzir as sessões

```bash
uv run --locked --extra "$perfil_torch" python -m har.cli avaliar
uv run --locked --extra "$perfil_torch" python -m har.cli reproduzir
```

Os comandos usam `outputs/selecao.json` e conferem os hashes do protocolo, do preparo e dos candidatos. `avaliar` gera a comparação nas **2.877 janelas elegíveis** do teste. `reproduzir` aplica o candidato escolhido na validação à grade completa de **5.053 janelas nas 19 sessões oficiais**. Cada previsão é emitida no fim da janela e mostrada numa faixa retrospectiva de 1,28 s.

As métricas, o candidato escolhido e as latências registrados em `outputs/` pertencem à execução realizada. O [relatório em docs](docs/resultados.md) registra a execução de referência.

### 6. Gerar o relatório e executar o notebook

```bash
uv run --locked --extra "$perfil_torch" python -m har.cli relatar
uv run --locked --extra "$perfil_torch" jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=120 --output-dir=outputs/notebooks \
  --output=demonstracao_hapt_executada notebooks/demonstracao_hapt.ipynb
```

O relatório da execução fica em `outputs/relatorio/`. Use `relatar --destino docs` para atualizar os arquivos de referência do repositório com a execução selecionada.

O notebook executado fica em `outputs/notebooks/demonstracao_hapt_executada.ipynb`. Para explorar os dados, abra o [notebook-fonte](notebooks/demonstracao_hapt.ipynb) com `uv run --locked --extra "$perfil_torch" jupyter notebook notebooks/demonstracao_hapt.ipynb`. Altere `EXPERIMENTO`, `PARTICIPANTE` ou `RECORTE_SEGUNDOS` na primeira célula e execute todas as células. A sessão inicial é 03/02. O Jupyter precisa poder iniciar um kernel Python local.

### 7. Rodar os testes

```bash
uv run --locked --extra "$perfil_torch" pytest -q
```

## Onde encontrar as saídas

| Caminho                | Conteúdo                                                                             |
| ---------------------- | ------------------------------------------------------------------------------------ |
| `outputs/dados/`       | Auditoria, partições, janelas, normalização e hashes do preparo                      |
| `outputs/execucoes/`   | Modelos, configurações e validação de cada execução                                  |
| `outputs/selecao.json` | Candidatos congelados e modelo da demonstração                                       |
| `outputs/teste/`       | Predições, F1 macro, MCC, métricas por classe e pessoa, confusões e latências em CPU |
| `outputs/replay/`      | Predições, anotações e seis canais por sessão, durações, eventos e figuras           |
| `outputs/relatorio/`   | Relatório, tabela de modelos e figuras exportadas                                    |
| `outputs/notebooks/`   | Cópia executada do notebook                                                          |

O Git versiona código, configuração, dependências fixadas, notebook-fonte e documentação de referência em `docs/`. O ambiente `.venv/`, a base em `data/` e as saídas de execução em `outputs/` ficam locais.

## Repetir ou separar execuções

- **Nova sequência completa.** Escolha uma pasta nova, por exemplo `outputs/replica`, e passe `--saida outputs/replica` a `auditar`, `preparar`, `treinar`, `congelar`, `avaliar`, `reproduzir` e `relatar`. Para ler essas saídas no notebook, use `PASTA_SAIDAS = "outputs/replica"` e ajuste o `--output-dir` do nbconvert. O cache do HAPT é compartilhado.
- **Treinos repetidos.** As pastas ganham sufixos como `cnn1d_base_seed42_02`. Para comparar com um RF específico, passe `--referencia-rf` com o caminho da execução. Para selecionar identificadores específicos antes de congelar, repita `--execucao ID` com pelo menos uma execução de cada família. Uma seleção já congelada só é reutilizada se suas entradas coincidirem.
- **Teste ou reprodução repetidos.** Use os nomes de pasta informados por `avaliar` e `reproduzir`. Por exemplo, `relatar --teste-dir outputs/teste_02 --replay-dir outputs/replay_02` exporta esses resultados se corresponderem à mesma seleção. No notebook, ajuste `PASTA_TESTE` e `PASTA_REPLAY` para os nomes correspondentes.
- **Protocolo alternativo.** Passe `--config caminho.toml` antes de cada subcomando e use uma pasta de saídas própria. O teste e a reprodução conferem o hash do protocolo registrado na seleção.

Para consultar os argumentos de um comando, execute `uv run --locked --extra "$perfil_torch" python -m har.cli COMANDO --help`.
