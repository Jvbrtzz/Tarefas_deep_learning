# Análise de sentimentos em avaliações de restaurantes

Guia do código e roteiro para uma apresentação de **5 minutos em 5 slides**.

## Fluxo do projeto

**`dataset.csv` → preparação → treino e validação → teste e exportação → previsão de novas frases**

1. **Preparação — [preparar_dataset.py](preparar_dataset.py)**. `carregar_dataset()` lê o CSV, normaliza caracteres e espaços, verifica textos duplicados e retorna as partições já definidas. São 48 exemplos de treino, 16 de validação e 16 de teste. O texto é a entrada do modelo e o sentimento é o rótulo esperado.
2. **Treino — [treinar.py](treinar.py)**. O script carrega o tokenizador e o BERTimbau pré-treinado. Os pesos do último bloco do encoder, do *pooler* e do classificador podem ser atualizados. A cada época, `modelo.train()` ativa o modo de treino, e os 48 exemplos são embaralhados e agrupados em 6 lotes de 8. A função `tokenizar()` converte as frases de cada lote em números antes do *forward*.
3. **Validação, teste e exportação**. `avaliar()` mede o F1 macro na validação ao fim de cada época. Depois das 5 épocas, o código restaura os pesos da melhor época, avalia o conjunto de teste e salva o modelo, o tokenizador, as [métricas](resultados/metricas.json) e as [previsões do teste](resultados/previsoes_teste.csv).
4. **Previsão — [prever.py](prever.py)**. `carregar_modelo()` lê o modelo salvo. `prever()` tokeniza os novos comentários e faz um *forward* para escolher a classe de maior escore. É possível classificar frases isoladas ou ler um arquivo em lotes.
5. **Desafio em pares — [avaliar_pares.py](avaliar_pares.py)**. Carrega o modelo salvo e avalia 10 pares de frases. Um par só conta como acerto quando o modelo prevê corretamente os dois rótulos. O resultado fica em [métricas do desafio](resultados/metricas_pares.json) e [previsões por par](resultados/previsoes_pares.csv).
6. **Comparação — [comparar_modelos.py](comparar_modelos.py)**. Treina TF-IDF com regressão logística nas mesmas 48 frases, avalia os dois modelos nos mesmos conjuntos e mede a ordem das pontuações dentro de cada par. As métricas ficam no [relatório comparativo](resultados/comparacao_modelos.json).

O trecho abaixo, dentro de `treinar.py`, executa uma atualização dos pesos por lote.

```python
otimizador.zero_grad()                           # Limpa os gradientes anteriores
perda = modelo(**entradas, labels=rotulos).loss    # Forward: gera os escores e calcula a perda
perda.backward()                                 # Calcula os gradientes
otimizador.step()                                # Atualiza os pesos treináveis
```

## Roteiro dos slides

### Slide 1 – Problema e Objetivo · 40 s

**No slide**

- Avaliações de restaurantes em português brasileiro.
- Classificação em **positivo** ou **negativo**.
- Avaliação de um Transformer com poucos exemplos e frases que mudam de sentido.

**Para falar**

- Separar elogios de reclamações ajuda um restaurante a identificar o que funciona e o que precisa melhorar.
- Escolhemos esse tema porque uma frase curta pode misturar opiniões. Queríamos observar como o modelo lidaria com essas situações.

### Slide 2 – Dataset · 55 s

**No slide**

- **100 frases no total:** 80 avaliações fictícias no conjunto principal e 20 frases no desafio.
- Temas do conjunto principal: comida, atendimento, ambiente e tempo de espera.
- “A pizza tinha borda dourada e chegou bem quente.” (**positivo**)
- “Meu amigo terminou de comer antes de trazerem o meu prato.” (**negativo**)
- Divisão do conjunto principal: **48 treino, 16 validação e 16 teste**. Desafio: **10 pares reservados**.

**Para falar**

- As 80 avaliações originais foram redigidas e rotuladas por IA. As 20 frases adicionais foram fornecidas pelo usuário, já separadas em positivas e negativas, e foram reservadas para o desafio.
- Cada partição tem a mesma quantidade de positivas e negativas. Normalizamos caracteres e espaços, conferimos duplicatas e preservamos palavras como “não”, que podem inverter o sentido.

### Slide 3 – Arquitetura Utilizada · 1 min

**No slide**

- **BERTimbau Base**, encoder Transformer pré-treinado em português.
- Texto → tokenizador → encoder → classificador.
- Ajuste do último bloco do encoder, do *pooler* e do classificador.
- 5 épocas · lote de 8 · AdamW · taxa de `5e-5` · até 64 tokens.
- Modelo de referência: TF-IDF de palavras e pares de palavras com regressão logística.

**Para falar**

- O BERTimbau já tem representações do português. Como tínhamos 48 frases de treino, reaproveitamos o pré-treinamento e ajustamos só as camadas finais.
- O tokenizador transforma o texto em números. O encoder considera o contexto das palavras e o classificador produz um escore para cada classe.
- A cada lote, o código calcula a perda e atualiza os pesos treináveis. No fim de cada época, mede o F1 macro na validação.
- Para comparar, treinamos uma regressão logística nas mesmas 48 frases. Ela usa pesos de palavras e pares de palavras consecutivas calculados pelo TF-IDF.

### Slide 4 – Resultados · 1 min 30 s

**No slide**

- **Época 3 selecionada pela validação.** Da época 3 para a 5, a perda de treino caiu de **0,629 para 0,526**, e o F1 macro de validação caiu de **0,600 para 0,561**.

| Medida | BERTimbau | TF-IDF + regressão |
| --- | ---: | ---: |
| Acurácia no teste original | **81,25%** (13/16) | 50% (8/16) |
| F1 macro no teste original | **0,812** | 0,500 |
| Frases corretas no desafio | 10/20 | **13/20** |
| Pares com ambos os rótulos corretos | 0/10 | **3/10** |
| Pares com pontuações na ordem correta | **10/10** | 8/10 |

- Matriz de confusão do BERTimbau no teste original com 7 de 8 positivas e 6 de 8 negativas classificadas corretamente.
- No desafio, “Eu recomendo esse restaurante pela qualidade da comida” e “Eu **não** recomendo esse restaurante pela qualidade da comida” receberam o rótulo **positivo** do BERTimbau. A regressão acertou os dois rótulos.

**Para falar**

- Escolhemos a época 3 pela validação. No teste original, o BERTimbau acertou 13 frases e a regressão acertou 8.
- No desafio, acertar um par exigia os dois rótulos corretos. A regressão acertou três pares. O BERTimbau previu positivo nas 20 frases, então acertou metade das frases e nenhum par completo.
- Mesmo assim, o BERTimbau deu uma pontuação maior para positivo à frase positiva em todos os pares. No exemplo, colocar “não” baixou a pontuação de 61,35% para 54,92%. O sentido mudou, a pontuação caiu e a previsão continuou positiva.

**Exemplos extras do teste original, se houver perguntas**

- “Não precisei pôr nada no caldo, que já estava bem temperado.” → **positivo** (acerto).
- “O lanche era gostoso, mas perdi o ônibus com a demora do pedido.” → previsto **positivo**, com rótulo **negativo** (erro).

### Slide 5 – Limitações e Conclusões · 55 s

**No slide**

- **O desafio revelou uma falha de generalização.** O BERTimbau ordenou corretamente **10/10 pares**, mas acertou os dois rótulos em **0/10**.
- **Poucos dados para treinar e avaliar.** Foram 48 frases de treino e 16 de validação. A queda do F1 nas últimas épocas sugere sobreajuste.
- **Melhoria proposta.** Incluir mais negações e opiniões mistas no treino, revisar os rótulos entre duas pessoas e reservar pares inéditos para o teste.
- **Aprendizado.** A comparação com a regressão e a análise dos pares mostraram falhas que a acurácia do teste original deixava passar.

**Para falar**

- No teste original, o BERTimbau acertou 13 de 16 frases. No desafio, deu uma pontuação maior à frase positiva em todos os pares, mas classificou as 20 frases como positivas. A regressão acertou os dois rótulos em três pares.
- Como o treino teve só 48 frases e a validação só 16, a queda do F1 enquanto a perda de treino diminuía é um indício de sobreajuste. Os resultados descrevem esta amostra de frases fictícias.
- Para verificar se o modelo melhora, incluiríamos mais negações e opiniões mistas no treino, revisaríamos os rótulos em dupla e repetiríamos a comparação com pares novos e avaliações reais reservadas para o teste.
