# Análise de sentimentos em avaliações de restaurantes

## Problema e objetivo

Quem recebe muitas avaliações curtas precisa identificar rapidamente elogios e reclamações. A proposta é classificar cada comentário em português brasileiro como **positivo** ou **negativo** usando um Transformer. O modelo receberá apenas o texto. O objetivo do experimento é verificar o desempenho com poucos exemplos e examinar como o modelo lida com negações e opiniões mistas.

## Dataset

O arquivo [dataset.csv](dataset.csv) contém **80 avaliações fictícias**, com 40 exemplos de cada classe. As frases foram redigidas e rotuladas individualmente por IA nesta conversa para simular situações de restaurante. A construção partiu de quatro temas (comida, atendimento, ambiente e espera) e incluiu elogios, queixas e frases com ressalvas. Para comentários mistos, o rótulo segue a opinião predominante. Comentários neutros ou sem uma opinião predominante ficam fora do escopo.

| Texto | Rótulo |
| --- | --- |
| O peixe veio suculento e no ponto que pedi. | Positivo |
| A atendente me interrompeu toda vez que tentei explicar o pedido. | Negativo |

A divisão está registrada no CSV e distribui os quatro temas e as duas polaridades entre as partições. São **48 exemplos para treino**, **16 para validação** e **16 para teste**. As colunas `id`, `tema` e `particao` servem para identificação, análise e separação dos dados. A entrada do modelo será `texto` e o alvo será `sentimento`.

O preparo normaliza a representação Unicode, ajusta espaços e verifica duplicatas. Acentos, pontuação e palavras de negação são preservados. Execute `python preparar_dataset.py` na pasta `Projeto_Final` para conferir as contagens. O script usa apenas a biblioteca padrão do Python.

## Como executar

Na pasta `Projeto_Final`, instale as dependências em um ambiente Python 3.10 a 3.12. Para reproduzir a execução de referência em CPU, rode:

```text
python -m pip install -r requirements.txt
python treinar.py --dispositivo cpu
python prever.py "O almoço estava delicioso." "Esperei uma hora e fui embora."
```

O primeiro treino baixa cerca de 438 MB de pesos públicos do [BERTimbau Base](https://huggingface.co/neuralmind/bert-base-portuguese-cased), com a revisão fixada no código. O argumento `--dispositivo auto` é o padrão e escolhe CUDA quando disponível, com CPU como alternativa. O comando `python treinar.py --help` mostra parâmetros como tamanho do lote, número de épocas, caminho do CSV e pasta de saída.

No Windows ou Linux, quem vai usar apenas CPU pode instalar a distribuição menor do PyTorch antes de rodar `pip install -r requirements.txt`. Consulte as [opções de instalação do PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/#v271).

```text
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

Para usar um modelo já treinado, compartilhe a pasta `resultados/modelo` inteira (cerca de 436 MB) com o código de previsão e as dependências. Essa pasta é ignorada pelo Git e deve ser copiada à parte. Depois de instalar as dependências, a previsão usa apenas os arquivos locais e funciona sem conexão. O argumento `--modelo CAMINHO` aceita um checkpoint em outro diretório.

Para classificar um arquivo UTF-8 com uma avaliação por linha, rode `python prever.py --arquivo comentarios.txt --lote 16`. A entrada é lida em lotes e a saída contém um objeto JSON por avaliação. O campo `probabilidade` é a pontuação softmax da classe escolhida.

## Modelo e avaliação

O BERTimbau é um Transformer pré-treinado para português brasileiro. O código ajusta o último bloco do encoder, o pooler e a camada de classificação binária. Os demais pesos ficam congelados. Os padrões são 5 épocas, lote de 8, AdamW com taxa de aprendizado de `5e-5`, até 64 tokens por texto e semente 42.

O treino seleciona a época de maior F1 macro na validação. Em caso de empate, mantém a primeira. O teste é executado após essa seleção. A pasta `resultados` contém `metricas.json` com acurácia, F1 macro, matriz de confusão e configuração da execução, `previsoes_teste.csv` com os rótulos e previsões e `modelo/` com o checkpoint e o tokenizador. A semente e a revisão fixas facilitam a reprodução, embora o dispositivo e as versões das dependências possam afetar os resultados.

Na execução de referência em CPU, a época 3 foi selecionada. O modelo acertou 13 de 16 avaliações de teste, com acurácia de 81,25% e F1 macro de 0,812.

O dataset é pequeno, fictício e restrito a um domínio. O estilo das frases e o julgamento de polaridade podem refletir escolhas feitas durante a elaboração. A classe neutra está fora do escopo e cada acerto no teste altera a acurácia em 6,25 pontos percentuais. Os resultados descrevem esse conjunto de teste. Avaliar o desempenho em restaurantes reais exigiria uma amostra independente de avaliações reais.
