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


# Configurações simples para o exercício
MODELO = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "claritystorm/cfpb-consumer-complaints"
MAX_EXEMPLOS = 240
MAX_TOKENS = 512
EPOCAS = 1
SEMENTE = 42

saida = Path(__file__).parent / "resultados"
saida.mkdir(parents=True, exist_ok=True)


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


def criar_resposta(exemplo, urgencia):
    """Produz uma resposta segura usada como alvo do treinamento."""
    produto = texto(exemplo["sub_product"], texto(exemplo["product"]))
    problema = texto(exemplo["issue"]).lower()
    prioridade = (
        " Your report has been marked as high priority."
        if urgencia == "alta"
        else ""
    )

    return (
        f"Thank you for contacting us. We understand that your complaint "
        f"concerns {produto} and, specifically, {problema}. "
        "We have registered your case for review. Please keep any supporting "
        f"documents and reference numbers available.{prioridade} Our service "
        "team will contact you with the next steps."
    )


def criar_exemplo_instrucional(exemplo):
    """Transforma uma reclamação em conversa de instrução e resposta."""
    urgencia = estimar_urgencia(exemplo)
    problema = texto(exemplo["issue"])
    subproblema = texto(exemplo["sub_issue"], "")
    if subproblema:
        problema = f"{problema} - {subproblema}"

    resposta = {
        "categoria": texto(exemplo["product_normalised"], texto(exemplo["product"])),
        "produto_servico": texto(exemplo["sub_product"], texto(exemplo["product"])),
        "urgencia": urgencia,
        "problema_principal": problema,
        "resposta_inicial": criar_resposta(exemplo, urgencia),
    }

    mensagens = [
        {
            "role": "system",
            "content": (
                "Você faz a triagem inicial de reclamações de consumidores. "
                "Responda somente com JSON válido contendo: categoria, "
                "produto_servico, urgencia, problema_principal e resposta_inicial. "
                "A urgencia deve ser exatamente alta, média ou baixa. "
                "Não invente telefones, prazos, protocolos ou fatos que não estejam "
                "na reclamação. A resposta inicial deve apenas reconhecer o relato "
                "e informar que o caso será analisado, sem concluir a investigação, "
                "atribuir culpa, fornecer contatos ou usar placeholders. "
                "Escreva a resposta inicial no idioma do cliente."
            ),
        },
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


# 1. Carregar somente reclamações que possuem narrativa textual
dados = load_dataset(DATASET, split="train")
dados = dados.filter(
    lambda exemplo: exemplo["consumer_narrative"] is not None
    and len(exemplo["consumer_narrative"].strip()) >= 40
)
dados = dados.shuffle(seed=SEMENTE).select(range(min(MAX_EXEMPLOS, len(dados))))

if len(dados) < 10:
    raise ValueError("O dataset não possui exemplos suficientes com narrativa.")


# 2. Criar e salvar o dataset instrucional
dados = dados.map(criar_exemplo_instrucional)

with (saida / "dataset_instrucional.jsonl").open("w", encoding="utf-8") as arquivo:
    for mensagens in dados["messages"]:
        arquivo.write(json.dumps({"messages": mensagens}, ensure_ascii=False) + "\n")


# 3. Separar treino e teste
partes = dados.train_test_split(test_size=0.10, seed=SEMENTE)
treino = partes["train"]
teste = partes["test"]


# 4. Carregar o Qwen
tokenizer = AutoTokenizer.from_pretrained(MODELO)
tokenizer.pad_token = tokenizer.eos_token

tipo = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
modelo = AutoModelForCausalLM.from_pretrained(
    MODELO,
    dtype=tipo,
    device_map="auto",
)


# 5. Gerar respostas antes do LoRA
exemplos_avaliacao = teste.select(range(min(3, len(teste))))
comparacao = []

for exemplo in exemplos_avaliacao:
    mensagens_entrada = exemplo["messages"][:2]
    comparacao.append(
        {
            "reclamacao": exemplo["consumer_narrative"],
            "resposta_esperada": exemplo["messages"][2]["content"],
            "antes_lora": gerar_resposta(modelo, tokenizer, mensagens_entrada),
        }
    )


# 6. Converter as conversas em texto no formato de chat do Qwen
treino = treino.map(
    lambda exemplo: {
        "text": tokenizer.apply_chat_template(
            exemplo["messages"], tokenize=False, add_generation_prompt=False
        )
    }
)


# 7. Configurar e treinar os adaptadores LoRA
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
    dataset_text_field="text",
    max_seq_length=MAX_TOKENS,
    num_train_epochs=EPOCAS,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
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


# 8. Gerar novamente as mesmas respostas, agora com LoRA
treinador.model.config.use_cache = True

for i, exemplo in enumerate(exemplos_avaliacao):
    comparacao[i]["depois_lora"] = gerar_resposta(
        treinador.model,
        tokenizer,
        exemplo["messages"][:2],
    )


# 9. Salvar a comparação
tabela = pd.DataFrame(comparacao)
tabela.to_csv(saida / "comparacao_antes_depois.csv", index=False, encoding="utf-8-sig")

print("\nTREINAMENTO CONCLUÍDO")
print(f"Exemplos de treino: {len(treino)}")
treinador.model.print_trainable_parameters()
print(f"Resultados salvos em: {saida.resolve()}")

