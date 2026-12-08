"""Central inteligente de atendimento com Qwen e fine-tuning LoRA."""

import json
import os
from pathlib import Path

# Evita conflito com TensorFlow/Keras: este exercício usa somente PyTorch.
os.environ["USE_TF"] = "0"

import pandas as pd
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


MODELO = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "claritystorm/cfpb-consumer-complaints"
MAX_EXEMPLOS = 240
MAX_TOKENS = 512
EPOCAS = 1
SEMENTE = 42

INSTRUCAO = (
    "Você faz a triagem inicial de reclamações de consumidores. "
    "Responda somente com JSON válido contendo: categoria, "
    "produto_servico, urgencia, problema_principal e resposta_inicial. "
    "A urgencia deve ser exatamente alta, média ou baixa. "
    "Não invente telefones, prazos, protocolos ou fatos que não estejam "
    "na reclamação. A resposta inicial deve apenas reconhecer o relato "
    "e informar que o caso será analisado, sem concluir a investigação, "
    "atribuir culpa, fornecer contatos ou usar placeholders. "
    "Escreva a resposta inicial no idioma do cliente."
)


def texto(valor, padrao="Não informado"):
    """Converte valores vazios do dataset em um texto padrão."""
    if valor is None or pd.isna(valor) or not str(valor).strip():
        return padrao
    return str(valor).strip()


def estimar_urgencia(exemplo):
    """Cria um rótulo didático de urgência a partir de palavras-chave."""
    conteudo = " ".join(
        [
            texto(exemplo["consumer_narrative"], ""),
            texto(exemplo["issue"], ""),
            texto(exemplo["sub_issue"], ""),
        ]
    ).lower()

    termos_altos = [
        "fraud", "identity theft", "stolen", "unauthorized",
        "foreclosure", "eviction", "lawsuit", "court",
        "can't access", "cannot access",
    ]
    termos_medios = [
        "late", "delay", "fee", "payment", "collection",
        "incorrect", "dispute", "investigation",
    ]

    if any(termo in conteudo for termo in termos_altos):
        return "alta"
    if any(termo in conteudo for termo in termos_medios):
        return "média"
    return "baixa"


def criar_resposta(produto, problema, urgencia):
    """Monta a resposta esperada que será usada no treinamento."""
    prioridade = " Your report has been marked as high priority." if urgencia == "alta" else ""

    return (
        f"Thank you for contacting us. We understand that your complaint "
        f"concerns {produto} and, specifically, {problema.lower()}. "
        "We have registered your case for review. Please keep any supporting "
        f"documents and reference numbers available.{prioridade} Our service "
        "team will contact you with the next steps."
    )


def criar_exemplo_instrucional(exemplo):
    """Transforma uma reclamação em conversa de instrução e resposta."""
    produto = texto(exemplo["product"])
    produto_servico = texto(exemplo["sub_product"], produto)
    urgencia = estimar_urgencia(exemplo)
    problema = texto(exemplo["issue"])
    subproblema = texto(exemplo["sub_issue"], "")
    problema_principal = f"{problema} - {subproblema}" if subproblema else problema

    resposta = {
        "categoria": texto(exemplo["product_normalised"], produto),
        "produto_servico": produto_servico,
        "urgencia": urgencia,
        "problema_principal": problema_principal,
        "resposta_inicial": criar_resposta(produto_servico, problema, urgencia),
    }

    mensagens = [
        {"role": "system", "content": INSTRUCAO},
        {
            "role": "user",
            "content": f"Reclamação:\n{texto(exemplo['consumer_narrative'])}",
        },
        {
            "role": "assistant",
            "content": json.dumps(resposta, ensure_ascii=False),
        },
    ]

    return {"messages": mensagens}


def gerar_resposta(modelo, tokenizer, mensagens):
    """Gera somente a parte nova da resposta do modelo."""
    prompt = tokenizer.apply_chat_template(
        mensagens,
        tokenize=False,
        add_generation_prompt=True,
    )
    entradas = tokenizer(prompt, return_tensors="pt").to(modelo.device)

    modelo.eval()
    modelo.generation_config.temperature = None
    modelo.generation_config.top_p = None
    modelo.generation_config.top_k = None
    with torch.no_grad():
        ids = modelo.generate(
            **entradas,
            max_new_tokens=220,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    novos_ids = ids[0, entradas["input_ids"].shape[1]:]
    return tokenizer.decode(novos_ids, skip_special_tokens=True).strip()


# 1. Carregar as reclamações e preparar o dataset instrucional
saida = Path(__file__).parent / "resultados"
saida.mkdir(parents=True, exist_ok=True)

dados = load_dataset(DATASET, split="train")
dados = dados.filter(
    lambda exemplo: exemplo["consumer_narrative"] is not None
    and len(exemplo["consumer_narrative"].strip()) >= 40
)
dados = dados.shuffle(seed=SEMENTE).select(range(min(MAX_EXEMPLOS, len(dados))))

if len(dados) < 10:
    raise ValueError("O dataset não possui exemplos suficientes com narrativa.")


dados = dados.map(criar_exemplo_instrucional)
dados.select_columns("messages").to_json(
    str(saida / "dataset_instrucional.jsonl"), force_ascii=False
)

partes = dados.train_test_split(test_size=0.10, seed=SEMENTE)
treino = partes["train"]
teste = partes["test"]
exemplos_avaliacao = teste.select(range(min(3, len(teste))))


# 2. Carregar o Qwen e gerar as respostas antes do LoRA
tokenizer = AutoTokenizer.from_pretrained(MODELO)
tokenizer.pad_token = tokenizer.eos_token

usa_cuda = torch.cuda.is_available()
usa_bf16 = usa_cuda and torch.cuda.is_bf16_supported()
modelo = AutoModelForCausalLM.from_pretrained(
    MODELO,
    dtype=torch.bfloat16 if usa_bf16 else torch.float32,
    device_map="auto",
)

respostas_antes = [
    gerar_resposta(modelo, tokenizer, exemplo["messages"][:2])
    for exemplo in exemplos_avaliacao
]

# 3. Treinar o LoRA com as conversas da coluna messages
config_lora = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

config_treino = SFTConfig(
    output_dir=str(saida / "checkpoints"),
    max_seq_length=MAX_TOKENS,
    num_train_epochs=EPOCAS,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    fp16=usa_cuda and not usa_bf16,
    bf16=usa_bf16,
    seed=SEMENTE,
)

treinador = SFTTrainer(
    model=modelo,
    args=config_treino,
    train_dataset=treino,
    processing_class=tokenizer,
    peft_config=config_lora,
)

treinador.train()
treinador.model.save_pretrained(saida / "adaptador_lora")
tokenizer.save_pretrained(saida / "adaptador_lora")


# 4. Gerar as respostas com LoRA e salvar a comparação
treinador.model.config.use_cache = True

comparacao = []
for exemplo, antes in zip(exemplos_avaliacao, respostas_antes):
    mensagens = exemplo["messages"]
    depois = gerar_resposta(
        treinador.model,
        tokenizer,
        mensagens[:2],
    )
    comparacao.append({
        "reclamacao": exemplo["consumer_narrative"],
        "resposta_esperada": mensagens[2]["content"],
        "antes_lora": antes,
        "depois_lora": depois,
    })

tabela = pd.DataFrame(comparacao)
tabela.to_csv(saida / "comparacao_antes_depois.csv", index=False, encoding="utf-8-sig")

print("\nTREINAMENTO CONCLUÍDO")
print(f"Exemplos de treino: {len(treino)}")
treinador.model.print_trainable_parameters()
print(f"Resultados salvos em: {saida.resolve()}")

