# Do movimento à previsão de atividade

É possível distinguir uma pessoa caminhando de outra subindo escadas usando o movimento de um telefone preso à cintura? Neste projeto, seis modelos recebem trechos das mesmas gravações e tentam identificar seis classes (caminhando, subindo escadas, descendo escadas, sentado, em pé e deitado). O experimento mede o acerto em pessoas que os modelos nunca viram durante o treino. A demonstração reproduz as gravações offline.

## O que existe em uma gravação

O HAPT reúne 61 sessões de 30 voluntários. A cada segundo, o telefone registrou 50 leituras. Cada leitura registra a aceleração em três eixos e a velocidade angular nos mesmos três eixos, totalizando seis números. As anotações informam qual atividade ou transição ocorreu em cada intervalo. Elas fornecem o gabarito para aprender e avaliar.

O comando `obter-dados` procura uma cópia extraída ou um ZIP local e recorre à UCI quando precisa baixar a base. Antes de extrair o ZIP, calcula o hash SHA-256 do arquivo e confere se ele coincide com o valor registrado no protocolo. Isso permite detectar alterações no ZIP. O comando `auditar` confere o pareamento dos sensores, as dimensões dos sinais, os participantes e os limites das anotações. A auditoria verifica também as tabelas oficiais da UCI. O preparo dos modelos parte dos seis sinais brutos. [Guia de dados](dados.md) · [Protocolo do experimento](../configs/protocolo.toml)

## Como surge um exemplo de treino

Imagine uma gravação começando no instante zero. A primeira **janela** reúne os primeiros 2,56 segundos, ou 128 leituras de cada um dos seis canais. A próxima começa em 1,28 s e termina em 3,84 s. As duas compartilham metade das amostras. Para receber o rótulo “sentado”, por exemplo, a janela inteira precisa caber em um único intervalo anotado como sentado. O preparo guarda também as janelas de transição, as que atravessam limites e as que ficam sem anotação, para reconstruir a cronologia depois.

Todas as gravações de uma pessoa ficam na mesma partição. Assim, duas janelas que contêm parte do mesmo passo jamais caem uma no treino e outra no teste.

| Partição      | Pessoas | Janelas de atividade | Para que serve                                                      |
| ------------- | ------: | -------------------: | ------------------------------------------------------------------- |
| Treino        |      17 |                5.771 | Aprender padrões e calcular a média e o desvio-padrão de cada canal |
| Validação     |       4 |                1.365 | Acompanhar as redes durante o treino e escolher modelos             |
| Teste oficial |       9 |                2.877 | Avaliar o desempenho final em novos participantes                   |

Cada janela ganha um identificador com sessão, pessoa e amostra inicial. Isso permite comparar as previsões dos seis modelos para exatamente o mesmo trecho e localizar um erro na gravação. [Janelamento e normalização](../har/windows.py)

## Seis maneiras de ler a mesma janela

| Modelo        | O que acontece com os 128 instantes                                                                                                                                                                                                                             |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Random Forest | Resume cada canal em média, desvio-padrão, mínimo, máximo e RMS, uma medida da magnitude do sinal. As 200 árvores usam esses 30 atributos para classificar a janela. A ordem dos instantes se perde nesse resumo.                                               |
| CNN 1D        | Aplica filtros que deslizam no tempo e combinam os seis canais. Uma primeira camada aprende 32 filtros de comprimento 7. Após reduzir a resolução temporal, outra aprende 64 filtros de comprimento 5. A média das respostas no tempo alimenta o classificador. |
| LSTM          | Lê um instante de cada vez. Portas aprendidas controlam que informação entra na memória e o que ela conserva. A saída oculta do último instante, com 64 valores, resume a janela.                                                                               |
| BiLSTM        | Usa duas LSTM com 64 unidades, uma em cada sentido da janela, e junta o estado final das duas, com 128 valores. A direção reversa só usa amostras da janela já recebida.                                                                                        |
| GRU           | Também percorre a janela em ordem e entrega 64 valores ao final. Usa portas de atualização e reinicialização para combinar o estado anterior com a leitura atual. Essa célula usa menos parâmetros que a LSTM do projeto.                                       |
| Transformer   | Converte cada leitura em 32 valores e acrescenta uma indicação da posição no tempo. Quatro cabeças de atenção relacionam os instantes dentro da janela. A média das representações alimenta o classificador.                                                    |

O Random Forest fornece a referência estatística. As cinco redes recebem os sinais padronizados com as médias e os desvios do treino. Cada rede produz seis escores e a classe com o maior escore vira a previsão. [Atributos da floresta](../har/features.py) · [Arquiteturas das redes](../har/models.py)

## Como os modelos são escolhidos

Uma **época** é uma passagem pelo conjunto de treino. O PyTorch treina as redes em lotes de 64 janelas. A entropia cruzada mede o erro dos escores diante dos rótulos, e o otimizador Adam ajusta os pesos. Ao fim de cada época, o código mede o **F1 macro** na validação. Esse indicador combina precisão e capacidade de encontrar os exemplos de cada classe, depois calcula a média dando o mesmo peso às seis atividades.

Quando o F1 macro melhora pelo menos 0,0001, o programa guarda uma cópia dos pesos, chamada **checkpoint**. O treino termina após sete épocas sem esse ganho ou ao completar 40 épocas. O programa recarrega o melhor checkpoint aceito e confere as previsões. [Rotina de treino](../har/train_torch.py)

O comando `congelar` registra um candidato por família e escolhe o da demonstração pela validação. A ordenação usa F1 macro arredondado a três casas, seguido pelo MCC, pela menor latência p95 em CPU e pelo identificador da execução. O **MCC** é o coeficiente de correlação de Matthews calculado sobre as seis classes. O valor 1 corresponde à concordância perfeita entre previsão e anotação. A seleção registra os hashes dos dados e dos modelos para conferir sua identidade na avaliação. [Seleção dos candidatos](../har/selection.py)

## Duas escalas: a janela e a gravação

O projeto avalia os modelos em duas escalas, porque elas respondem perguntas diferentes.

1. **Por janela.** Cada trecho de 2,56 s recebe uma das seis atividades e é comparado à anotação. Só entram as janelas que ficam inteiras dentro de uma atividade, que são 2.877 no teste. Essa escala responde "quantos trechos o modelo acerta?" e é medida com F1 macro, MCC, precisão, recall e matriz de confusão.
2. **Na gravação.** O modelo percorre a sessão inteira em ordem, inclusive transições e trechos sem anotação: são 5.053 janelas nas 19 sessões do teste. Cada decisão sai no fim da janela, uma a cada 1,28 s, e ocupa só o último 1,28 s antes da emissão. Assim, duas janelas vizinhas não contam duas vezes o trecho que compartilham, e as decisões formam uma linha do tempo contínua. Essa escala responde "o que a pessoa fez e por quanto tempo?" e é medida pela duração de cada atividade, pelo atraso até a primeira emissão correta depois de uma troca e pelas trocas indevidas por minuto.

Um bom resultado na primeira escala não garante um bom resultado na segunda. Erros isolados quase não mudam a duração, mas erros seguidos podem apagar uma postura inteira da linha do tempo. Na sessão 03/02, 34,30 s anotados como sentado viraram 0,00 s na previsão do Transformer. [Reprodução das sessões](../har/replay.py)

## Como ler o resultado e a demonstração

Na execução de referência em Python 3.14.10, o **Transformer** liderou a validação com F1 macro de **0,9477** e foi escolhido para a demonstração. Depois de congelar a seleção, os modelos classificaram as 2.877 janelas elegíveis do teste. A **CNN 1D** obteve **0,9096 de F1 macro** e **0,8911 de MCC**, atingindo a meta de 0,90 em F1 macro. O Random Forest alcançou 0,8785 de F1 macro. O **BiLSTM**, incluído depois dessa primeira avaliação com o mesmo protocolo, ficou com 0,8805 na validação e 0,8509 no teste, o menor F1 macro entre os seis. A mudança de ordem mostra por que o projeto reserva participantes para a avaliação final. Esses números descrevem uma configuração por família, uma semente e as condições de coleta do HAPT. [Resultados por modelo](resultados.md)

Na reprodução, o Transformer percorre as **5.053 janelas das 19 sessões** de teste, inclusive nos trechos ambíguos. A decisão sai ao fim de cada janela e colore retrospectivamente os últimos 1,28 s. Isso permite somar durações sem contar duas vezes a sobreposição.

No notebook, **03/02 significa sessão 03 do participante 02**. Entre 34,56 s e 37,12 s, a anotação indica “sentado” e o modelo emite “em pé”. A linha do tempo localiza o erro e o recorte dos sensores mostra o sinal que o modelo recebeu. Outro trecho ilustra uma troca reconhecida com 0,94 s de atraso entre o começo anotado e a primeira emissão correta. Esse atraso usa o relógio da gravação. Já o p95 em CPU mede quanto o computador leva para processar uma janela. [Notebook da demonstração](../notebooks/demonstracao_hapt.ipynb)

## Como começar no repositório

Para conhecer o resultado de imediato, abra o [relatório com as figuras](resultados.md). Para executar o experimento, siga o [passo a passo do README](../README.md) a partir da raiz do repositório. Ele cobre Linux x86-64, Python 3.14, instalação com `uv`, escolha do perfil CPU ou CUDA e comandos para cada etapa.

1. `obter-dados`, `auditar` e `preparar` localizam a base, verificam as gravações e geram as janelas.
2. `treinar` ajusta primeiro o Random Forest e depois cada rede. As execuções guardam o modelo, a configuração e as previsões de validação.
3. `congelar` grava a seleção. `avaliar` gera a comparação no teste e `reproduzir` gera as previsões por sessão.
4. `relatar` reúne a comparação, os erros e as figuras. O notebook lê as saídas de teste e de reprodução da seleção escolhida. Depois dessas etapas, basta mudar o participante ou a sessão na primeira célula para explorar outra gravação do teste.

O Git guarda o código, o protocolo, as versões das dependências, o notebook-fonte e a documentação de referência. A base fica localmente em `data/`. Os arquivos gerados em cada execução ficam em `outputs/`. Para conferir a implementação, o README também traz o comando de execução da suíte de testes.
