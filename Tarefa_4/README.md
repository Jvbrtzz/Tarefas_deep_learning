# Tarefa 4 - Central Inteligente de Atendimento com LLMs e LoRA

Este exercício usa o modelo `Qwen/Qwen2.5-0.5B-Instruct` e reclamações públicas do CFPB para:

1. ler reclamações reais;
2. classificar categoria, produto/serviço e urgência;
3. extrair o problema principal;
4. gerar uma resposta inicial;
5. criar um dataset instrucional;
6. treinar adaptadores LoRA;
7. comparar o modelo antes e depois do treinamento.

## Como executar

Recomenda-se Python 3.10 a 3.12 e uma GPU com CUDA. O script também funciona em CPU, mas o treinamento será mais demorado.

```powershell
cd Tarefa_4
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python central_atendimento_lora.py
```

Na primeira execução, o dataset e o modelo serão baixados do Hugging Face.

## Arquivos gerados

O script cria a pasta `resultados` com:

- `dataset_instrucional.jsonl`: conversas usadas no fine-tuning;
- `adaptador_lora/`: pesos LoRA e tokenizer;
- `comparacao_antes_depois.csv`: respostas do modelo antes e depois do LoRA.

Para deixar o exercício mais rápido, são usados no máximo 240 exemplos, uma época e apenas três reclamações na comparação. Esses valores podem ser alterados no início do script.

## Resultado da execução

- 240 exemplos instrucionais criados;
- 216 exemplos usados no treino e 24 reservados para teste;
- 1.081.344 parâmetros treináveis com LoRA, equivalentes a 0,2184% do modelo;
- perda observada nos registros de treino: de 2,87 para 1,93;
- as 3 respostas pós-LoRA foram geradas como JSON válido, com os cinco campos pedidos e urgência limitada a `alta`, `média` ou `baixa`.

O arquivo `comparacao_antes_depois.csv` contém as respostas completas usadas nessa verificação.

## Observação

A urgência é criada por uma regra simples de palavras-chave apenas para fins didáticos. Em uma solução real, os rótulos precisam ser validados pelo time de atendimento, e respostas geradas por IA devem passar por revisão humana. Com apenas uma época e um modelo de 0,5B, ainda pode haver classificação imprecisa ou informação inventada, mesmo quando o prompt proíbe esse comportamento.

Dataset: https://huggingface.co/datasets/claritystorm/cfpb-consumer-complaints  
Modelo: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
