# Obtenção e auditoria do HAPT

A auditoria inicial localiza a base, confere sua estrutura e gera os manifestos usados no preparo das janelas. Execute os comandos na raiz do repositório, depois de sincronizar o ambiente pelo procedimento do README.

```bash
uv run --locked python -m har.cli obter-dados
uv run --locked python -m har.cli auditar
uv run --locked pytest -q
```

## Origem e reuso da base

`obter-dados` procura uma pasta extraída em `data/hapt/` e depois a cópia HAPT ao lado do repositório. Em seguida, procura ZIPs nesses mesmos locais. O download oficial só ocorre quando faltam uma extração utilizável e um ZIP local. Antes de tornar o ZIP baixado disponível, o comando confere seu SHA-256 com o valor em `configs/protocolo.toml`. Um ZIP existente é mantido para novas extrações. [HAPT na UCI](https://doi.org/10.24432/C54G7M)

Use `--data-root` antes do subcomando para indicar uma pasta extraída em outro local.

```bash
uv run --locked python -m har.cli --data-root '/caminho/para/HAPT' auditar
```

O ZIP oficial usado nesta execução foi salvo em `data/hapt.zip` e extraído para `data/hapt/`. A transferência teve o mesmo SHA-256 do arquivo já disponível ao lado do repositório. Os arquivos no cache são ignorados pelo Git e podem ser regenerados a partir da origem registrada no protocolo.

## O que foi verificado

Os arquivos de sensores são pareados pelo número do experimento e pela pessoa. Cada par contém três eixos de acelerômetro e três de giroscópio, com o mesmo número de instantes. A auditoria valida valores finitos, vínculo e limites dos intervalos anotados e a separação por pessoa. As anotações são lidas assumindo origem 1 e fim inclusivo, a convenção registrada no protocolo.

Os 21 participantes do desenvolvimento oficial se dividem em 17 de treino e quatro de validação. Os nove indivíduos do teste oficial ficam em uma terceira partição. As contagens tabulares são obtidas dos rótulos, dos IDs de participantes e da lista de atributos vindos da UCI.

| Saída | O que contém |
|---|---|
| `outputs/dados/sessoes.csv` | 61 sessões, com pessoa, partição, caminhos dos sensores, número de amostras e de anotações, taxa e unidades. |
| `outputs/dados/particoes.json` | Os IDs das partições de treino, validação e teste. |
| `outputs/dados/auditoria.json` | Origem, hash do ZIP, contagens e metadados. Foram verificados 1.122.772 instantes, 1.214 anotações e 10.929 registros tabulares. |
| `outputs/figuras/sessao_treino_exp01_user01.png` | Os seis canais da primeira sessão de treino, alinhados aos intervalos anotados. |

O comando `auditar` pode ser repetido com a base local e aceita `--saida` para escolher outro diretório de saída. Os testes cobrem reuso da base, separação de pessoas, tamanho e conteúdo dos pares de sinais e limites das anotações.

## Preparo das janelas

A grade começa no início de cada sessão, com 128 instantes e avanço de 64. A 50 Hz, cada janela cobre 2,56 s e a seguinte começa 1,28 s depois. Uma janela entra na classificação supervisionada quando está inteira dentro de um intervalo anotado de uma das seis classes básicas. As janelas restantes ficam disponíveis para a reprodução cronológica da sessão.

| Categoria | Treino | Validação | Teste |
|---|---:|---:|---:|
| Atividade elegível | 5.771 | 1.365 | 2.877 |
| Transição dentro de um intervalo | 171 | 51 | 119 |
| Mista | 1.994 | 467 | 1.058 |
| Sem anotação | 2.086 | 495 | 999 |
| Total | 10.022 | 2.378 | 5.053 |

Cada partição tem um par de arquivos em `outputs/dados/janelas/`. O NPZ contém `X` em `float32`, com formato `[janelas, 128, 6]`, e os IDs na mesma ordem do CSV. No CSV, `row_idx` identifica a linha de `X`. Os limites são em amostras com origem zero e fim exclusivo. O ID de atividade fica vazio em janelas mistas ou sem anotação.

Os sinais em `X` preservam as unidades originais e a ordem `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. O arquivo `outputs/dados/normalizacao.npz` registra média e desvio-padrão populacional em `float64` para cada canal, calculados só nas 5.771 janelas elegíveis de treino. Esses valores são os parâmetros de normalização das redes. O Random Forest usa estatísticas extraídas das janelas em unidades originais.

`outputs/dados/preparo.json` reúne a geometria das janelas, as contagens e os hashes dos arquivos. Quem carrega uma partição verifica a correspondência entre protocolo, arquivo e manifesto.
