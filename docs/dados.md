# Obtenção e auditoria do HAPT

O projeto usa os sinais brutos do HAPT v2.1. Siga a instalação e a sequência de obtenção, auditoria e preparo no [guia de execução](../README.md). Esta página descreve como a base é localizada e como os sinais se tornam janelas.

## Origem e reuso da base

`obter-dados` procura uma pasta extraída em `data/hapt/` e depois a pasta vizinha definida em `configs/protocolo.toml`. Em seguida, procura `data/hapt.zip` e o ZIP vizinho. Na ausência dessas cópias, baixa o ZIP oficial. Antes de extrair, o comando verifica o SHA-256 registrado no protocolo. Um ZIP com hash divergente gera um erro para que o arquivo seja conferido. [HAPT na UCI](https://doi.org/10.24432/C54G7M)

Use `--data-root` antes do subcomando para indicar a pasta extraída que contém `RawData/`, `Train/`, `Test/` e `README.txt`. Por exemplo, para auditar uma pasta externa com o perfil já sincronizado:

```bash
uv run --locked --extra "$perfil_torch" python -m har.cli --data-root '/caminho/para/HAPT' auditar
```

Use a mesma pasta com `obter-dados`, `preparar` e `reproduzir` quando estiver trabalhando a partir dessa cópia. O cache em `data/` fica local e pode ser refeito a partir da origem do protocolo.

## Por que HAPT e não HAR

O HAPT é a versão atualizada da base HAR da UCI (ID 240). As duas têm as mesmas 30 pessoas, o mesmo Samsung Galaxy S II na cintura, as mesmas seis atividades e a mesma taxa de 50 Hz. A diferença está no que cada uma distribui:

| O que o projeto usa                                                      | HAR                                   | HAPT                                 |
| ------------------------------------------------------------------------ | ------------------------------------- | ------------------------------------ |
| Sinal contínuo de cada sessão, para a reprodução e a linha do tempo      | Não. Só janelas de 128 amostras       | Sim, em `RawData/`                   |
| Posição de cada janela na gravação                                       | Não. Cada janela traz só a pessoa     | Sim, pelo experimento e pela amostra |
| Transições posturais anotadas, usadas nas trocas e no atraso             | Não                                   | Sim, classes 7 a 12                  |
| Sinal bruto com gravidade, sem filtros, e regra de elegibilidade própria | Sinais já filtrados e janelas prontas | Sim                                  |

Com a HAR daria para comparar a classificação por janela. A reprodução das sessões, as durações, o atraso nas trocas e as trocas indevidas dependem das gravações contínuas e das anotações com início e fim, que só o HAPT tem. [HAR na UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## Verificações da auditoria

Os arquivos de sensores são pareados pelo número do experimento e pela pessoa. Cada par contém três eixos de acelerômetro e três de giroscópio, com o mesmo número de instantes. A auditoria valida valores finitos, vínculo e limites dos intervalos anotados e a separação por pessoa. As anotações são lidas assumindo origem 1 e fim inclusivo, a convenção registrada no protocolo.

Os 21 participantes do desenvolvimento oficial se dividem em 17 de treino e quatro de validação. Os nove indivíduos do teste oficial ficam em uma terceira partição. As contagens tabulares são obtidas dos rótulos, dos IDs de participantes e da lista de atributos vindos da UCI.

| Saída                                            | O que contém                                                                                                                     |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `outputs/dados/sessoes.csv`                      | 61 sessões, com pessoa, partição, caminhos dos sensores, número de amostras e de anotações, taxa e unidades.                     |
| `outputs/dados/particoes.json`                   | Os IDs das partições de treino, validação e teste.                                                                               |
| `outputs/dados/auditoria.json`                   | Origem, hash do ZIP, contagens e metadados. Foram verificados 1.122.772 instantes, 1.214 anotações e 10.929 registros tabulares. |
| `outputs/figuras/sessao_treino_exp01_user01.png` | Os seis canais da primeira sessão de treino, alinhados aos intervalos anotados.                                                  |

O comando `auditar` pode ser repetido com a base local e aceita `--saida` para escolher outro diretório de saída. Os testes cobrem reuso da base, separação de pessoas, tamanho e conteúdo dos pares de sinais e limites das anotações.

## Janelas e normalização

A grade começa no início de cada sessão, com 128 instantes e avanço de 64. A 50 Hz, cada janela cobre 2,56 s e a seguinte começa 1,28 s depois. Uma janela entra na classificação supervisionada quando está inteira dentro de um intervalo anotado de uma das seis classes básicas. As janelas restantes ficam disponíveis para a reprodução cronológica da sessão.

| Categoria                        | Treino | Validação | Teste |
| -------------------------------- | -----: | --------: | ----: |
| Atividade elegível               |  5.771 |     1.365 | 2.877 |
| Transição dentro de um intervalo |    171 |        51 |   119 |
| Mista                            |  1.994 |       467 | 1.058 |
| Sem anotação                     |  2.086 |       495 |   999 |
| Total                            | 10.022 |     2.378 | 5.053 |

Cada partição tem um par de arquivos em `outputs/dados/janelas/`. O NPZ contém `X` em `float32`, com formato `[janelas, 128, 6]`, e os IDs na mesma ordem do CSV. No CSV, `row_idx` identifica a linha de `X`. O `window_id` reúne experimento, participante e amostra inicial. Os limites são em amostras com origem zero e fim exclusivo. O ID de atividade fica vazio em janelas mistas ou sem anotação.

Os sinais em `X` preservam as unidades originais e a ordem `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. O arquivo `outputs/dados/normalizacao.npz` registra média e desvio-padrão populacional em `float64` para cada canal, calculados só nas 5.771 janelas elegíveis de treino. Esses valores são os parâmetros de normalização das redes. O Random Forest usa estatísticas extraídas das janelas em unidades originais.

`outputs/dados/preparo.json` reúne a geometria das janelas, as contagens e os hashes dos arquivos. Quem carrega uma partição verifica a correspondência entre protocolo, arquivo e manifesto.

### Janelas elegíveis por atividade

Cada célula mostra a contagem da atividade e o percentual em relação ao total da coluna. A base inteira soma as 10.013 janelas elegíveis de treino, validação e teste oficial. Os percentuais estão arredondados a uma casa decimal. As contagens vêm do campo `por_atividade` de cada partição em `outputs/dados/preparo.json`.

| Atividade            | Treino             | Validação          | Teste oficial      | Base inteira        |
| -------------------- | -----------------: | -----------------: | -----------------: | ------------------: |
| Caminhando           |        958 (16,6%) |        225 (16,5%) |        475 (16,5%) |       1.658 (16,6%) |
| Subindo escadas      |        817 (14,2%) |        198 (14,5%) |        450 (15,6%) |       1.465 (14,6%) |
| Descendo escadas     |        745 (12,9%) |        179 (13,1%) |        395 (13,7%) |       1.319 (13,2%) |
| Sentado              |      1.016 (17,6%) |        237 (17,4%) |        485 (16,9%) |       1.738 (17,4%) |
| Em pé                |      1.118 (19,4%) |        264 (19,3%) |        540 (18,8%) |       1.922 (19,2%) |
| Deitado              |      1.117 (19,4%) |        262 (19,2%) |        532 (18,5%) |       1.911 (19,1%) |
| **Total de janelas** | **5.771 (100,0%)** | **1.365 (100,0%)** | **2.877 (100,0%)** | **10.013 (100,0%)** |

Na validação, descida de escadas representa 13,1% das janelas e em pé representa 19,3%. O F1 macro faz a média simples dos seis F1 por classe. Cada atividade contribui com 1/6.
