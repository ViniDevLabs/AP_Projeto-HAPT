# Reconhecimento de atividades humanas no HAPT

O projeto comparou Random Forest, CNN 1D, LSTM, BiLSTM, GRU e Transformer para classificar seis atividades em gravações de acelerômetro e giroscópio. O maior F1 macro no teste oficial foi **0,9096**, com **CNN 1D**, que também obteve MCC de **0,8911**. O F1 macro atingiu a meta de 0,90 em CNN 1D.

Teste oficial e benchmark em CPU executados com **Python 3.14.10**.

## Dados e protocolo

O HAPT v2.1 contém 61 sessões de 30 voluntários gravadas com um Samsung Galaxy S II na cintura. São três eixos de acelerômetro e três de giroscópio, a 50 Hz. Foram usadas janelas de 128 amostras (2,56 s), com avanço de 64 amostras (1,28 s). Uma janela entra na comparação das seis classes se estiver inteira dentro de uma anotação de atividade. [HAPT na UCI](https://doi.org/10.24432/C54G7M)

| Partição      | Pessoas | Janelas elegíveis | Uso                                                       |
| ------------- | ------: | ----------------: | --------------------------------------------------------- |
| Treino        |      17 |             5.771 | Ajuste das árvores, dos pesos e da normalização das redes |
| Validação     |       4 |             1.365 | Parada antecipada e seleção                               |
| Teste oficial |       9 |             2.877 | Comparação dos candidatos congelados                      |

As partições são disjuntas por participante. Essa divisão impede que janelas sobrepostas do mesmo sinal sejam compartilhadas entre treino e avaliação. O teste usa os mesmos IDs e rótulos para os seis modelos.

## Modelos e métricas

O Random Forest classifica 30 estatísticas por janela, cinco por canal. A CNN 1D aprende filtros locais em duas convoluções temporais. LSTM, BiLSTM e GRU percorrem a sequência e classificam a partir do estado final da recorrência. O BiLSTM percorre a janela nos dois sentidos e junta o estado final de cada direção. A decisão continua emitida no fim da janela, então a direção reversa usa apenas amostras já recebidas. O Transformer projeta os seis canais, soma posições senoidais e usa autoatenção antes da classificação.

As redes usam normalização ajustada no treino, Adam e parada antecipada por F1 macro de validação. F1 macro dá o mesmo peso ao F1 das seis classes. O MCC multiclasse resume a concordância dos rótulos pela matriz de confusão. O modelo da demonstração foi escolhido na validação antes de abrir o teste.

O BiLSTM foi incluído depois da primeira avaliação do teste dos outros modelos, com o mesmo protocolo, a mesma semente e a mesma regra de seleção. Os demais candidatos foram reaproveitados sem novo treino.

## Resultados no teste oficial

| Modelo        | F1 macro validação | F1 macro teste | MCC teste | Acurácia teste | Δ F1 vs. RF | Mediana CPU (ms) | p95 CPU (ms) |
| ------------- | -----------------: | -------------: | --------: | -------------: | ----------: | ---------------: | -----------: |
| Random Forest |             0,8788 |         0,8785 |    0,8573 |         88,08% |           — |            6,971 |        7,257 |
| CNN 1D        |             0,9124 |         0,9096 |    0,8911 |         90,89% |     +0,0311 |            0,066 |        0,076 |
| LSTM          |             0,9066 |         0,8710 |    0,8448 |         87,07% |     -0,0075 |            0,228 |        0,243 |
| BiLSTM        |             0,8805 |         0,8509 |    0,8169 |         84,67% |     -0,0276 |            0,420 |        0,446 |
| GRU           |             0,9275 |         0,8647 |    0,8385 |         86,51% |     -0,0138 |            0,962 |        0,986 |
| Transformer   |             0,9477 |         0,8771 |    0,8531 |         87,73% |     -0,0014 |            0,198 |        0,222 |

O Transformer foi escolhido para a demonstração com F1 macro de 0,9477 na validação. No teste, seu F1 macro foi 0,8771 e sua posição foi 3ª. A exportação inclui parâmetros treináveis ou número de árvores, tempo de treino e métricas em precisão integral. [Tabela de métricas, custo e tempos](tabela-modelos.csv)

O benchmark inclui o preparo e a obtenção da classe para uma janela por chamada. Foram medidas as mesmas 500 janelas para cada modelo, com 50 chamadas de aquecimento e uma thread no 12th Gen Intel(R) Core(TM) i5-12450HX. Esses tempos dependem do ambiente de execução.

## Erros e variação entre pessoas

Para cada atividade, a precisão indica a fração de previsões daquela classe que estavam corretas. O recall indica a fração das janelas anotadas daquela classe que o modelo reconheceu. [Precisão, recall, F1 e suporte por atividade e modelo](metricas-por-atividade.csv)

Transformer previu em pé em 103 janelas anotadas como sentado. Esse foi o par mais frequente entre seus 353 erros e apareceu em 7 participantes. CNN 1D previu sentado em 105 janelas anotadas como em pé. Esse foi o par mais frequente entre seus 262 erros e apareceu em 3 participantes. O F1 macro do Transformer variou de 0,6443 (pessoa 10) a 0,9586 (pessoa 13).

![Matriz de confusão do modelo da demonstração em contagens e proporções](figuras/matriz-confusao.png)

A janela `exp03_user02_0001728` vai de 34,56 a 37,12 s. A atividade anotada é sentado e a previsão emitida ao fim é em pé. [Recorte com os seis canais](figuras/caso-erro.png)

## Reprodução das sessões

As seções anteriores avaliam cada janela isoladamente. Aqui as decisões são postas em ordem para formar a linha do tempo da gravação. Essa segunda escala mede durações, atrasos nas trocas e trocas indevidas, e mostra quando erros seguidos apagam uma atividade que a métrica por janela trata como poucos erros isolados.

O Transformer emitiu 5.053 previsões nas 19 sessões oficiais, incluindo janelas que cruzam transições e trechos sem rótulo. Cada decisão é emitida no fim da janela. A faixa prevista é retrospectiva e cobre os últimos 1,28 s até a emissão.

Na atividade anotada, a cobertura foi de 100,0%. Houve 273 trocas indevidas durante pares de emissões da mesma anotação, à taxa de 4,09 por minuto observado. Das 82 trocas elegíveis, 56 foram reconhecidas, 21 antecipadas e 5 ficaram sem acerto. A mediana de atraso dos eventos reconhecidos foi 1,31 s.

![Anotações e previsões na sessão 03/02](figuras/linha-do-tempo.png)

Na troca ilustrada, a nova atividade começa aos 55,38 s e a emissão correta chega aos 56,32 s. O atraso desse evento foi 0,94 s. [Recorte da troca reconhecida](figuras/troca-bem-acompanhada.png)

## Reprodutibilidade e alcance

Os comandos do projeto regeneram os resultados a partir da base, do protocolo e dos candidatos congelados. O notebook lê os arquivos da sessão e permite inspecionar os intervalos divergentes e os seis canais. [README](../README.md) · [Notebook](../notebooks/demonstracao_hapt.ipynb)

Os resultados descrevem uma configuração por família nas condições do HAPT, com nove pessoas no teste e o mesmo aparelho posicionado na cintura. Novos aparelhos, posições ou protocolos precisam de avaliação própria.
