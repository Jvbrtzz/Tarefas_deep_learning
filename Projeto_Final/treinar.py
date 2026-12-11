import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, BertForSequenceClassification, set_seed

from preparar_dataset import CLASSES, DATASET, carregar_dataset
from prever import RESULTADOS, escolher_dispositivo, prever, tokenizar

MODELO_BASE = "neuralmind/bert-base-portuguese-cased"
REVISAO = "94d69c95f98f7d5b2a8700c420230ae10def0baa"
LIMITE_TOKENS = 64
ROTULOS = {nome: indice for indice, nome in enumerate(CLASSES)}


def avaliar(modelo, tokenizador, exemplos, lote):
    previsoes = prever(modelo, tokenizador, [linha["texto"] for linha in exemplos], lote)
    matriz = [[0, 0], [0, 0]]
    linhas = []
    for exemplo, previsao in zip(exemplos, previsoes):
        real, previsto = ROTULOS[exemplo["sentimento"]], ROTULOS[previsao["previsao"]]
        matriz[real][previsto] += 1
        linhas.append({**exemplo, **previsao})

    f1_por_classe = []
    for indice in range(len(CLASSES)):
        acertos = matriz[indice][indice]
        total_real = sum(matriz[indice])
        total_previsto = sum(linha[indice] for linha in matriz)
        f1_por_classe.append(2 * acertos / (total_real + total_previsto))

    metricas = {
        "exemplos": len(exemplos),
        "acuracia": sum(matriz[i][i] for i in range(len(CLASSES))) / len(exemplos),
        "f1_macro": sum(f1_por_classe) / len(CLASSES),
        "ordem_das_classes": CLASSES,
        "matriz_confusao": matriz,
    }
    return metricas, linhas


def treinar(args):
    dados = carregar_dataset(args.dataset)
    if any({linha["sentimento"] for linha in exemplos} != set(CLASSES) for exemplos in dados.values()):
        raise ValueError("Treino, validação e teste devem conter exemplos das duas classes.")

    dispositivo = escolher_dispositivo(args.dispositivo)
    set_seed(args.seed)
    tokenizador = AutoTokenizer.from_pretrained(MODELO_BASE, revision=REVISAO, model_max_length=LIMITE_TOKENS)
    modelo = BertForSequenceClassification.from_pretrained(
        MODELO_BASE, revision=REVISAO, use_safetensors=False,
        id2label=dict(enumerate(CLASSES)), label2id=ROTULOS,
    ).to(dispositivo)
    modelo.requires_grad_(False)
    modelo.bert.encoder.layer[-1].requires_grad_(True)
    modelo.bert.pooler.requires_grad_(True)
    modelo.classifier.requires_grad_(True)
    treinaveis = {nome: peso for nome, peso in modelo.named_parameters() if peso.requires_grad}
    otimizador = torch.optim.AdamW(treinaveis.values(), lr=args.taxa)

    treino = dados["treino"]
    historico = []
    melhor_f1 = -1.0
    for epoca in range(1, args.epocas + 1):
        modelo.train()
        indices = torch.randperm(len(treino)).tolist()
        perda_total = 0.0
        for inicio in range(0, len(treino), args.lote):
            lote = [treino[i] for i in indices[inicio:inicio + args.lote]]
            entradas = tokenizar(tokenizador, [linha["texto"] for linha in lote], dispositivo)
            rotulos = torch.tensor([ROTULOS[linha["sentimento"]] for linha in lote], device=dispositivo)
            otimizador.zero_grad()
            perda = modelo(**entradas, labels=rotulos).loss
            perda.backward()
            otimizador.step()
            perda_total += perda.item() * len(lote)

        validacao, _ = avaliar(modelo, tokenizador, dados["validacao"], args.lote)
        f1 = validacao["f1_macro"]
        perda_media = perda_total / len(treino)
        historico.append({"epoca": epoca, "perda_treino": perda_media, "validacao": validacao})
        print(f"Época {epoca} | perda de treino {perda_media:.4f} | F1 macro validação {f1:.4f}", flush=True)
        if f1 > melhor_f1:
            melhor_f1, melhor_epoca = f1, epoca
            melhores_pesos = {nome: peso.detach().to("cpu", copy=True) for nome, peso in treinaveis.items()}

    modelo.load_state_dict(melhores_pesos, strict=False)
    teste, previsoes = avaliar(modelo, tokenizador, dados["teste"], args.lote)
    pasta_modelo = args.saida / "modelo"
    modelo.save_pretrained(pasta_modelo)
    tokenizador.save_pretrained(pasta_modelo)

    relatorio = {
        "configuracao": {
            "modelo_base": MODELO_BASE, "revisao": REVISAO, "seed": args.seed,
            "epocas": args.epocas, "lote": args.lote, "taxa": args.taxa,
            "limite_tokens": LIMITE_TOKENS, "dispositivo": str(dispositivo),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        },
        "melhor_epoca": melhor_epoca,
        "historico": historico,
        "teste": teste,
    }
    (args.saida / "metricas.json").write_text(json.dumps(relatorio, indent=2) + "\n", encoding="utf-8")
    with (args.saida / "previsoes_teste.csv").open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(previsoes[0]))
        escritor.writeheader()
        escritor.writerows(previsoes)
    print(f"Teste | acurácia {teste['acuracia']:.2%} | F1 macro {teste['f1_macro']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Treina e avalia o BERTimbau no dataset de avaliações.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--saida", type=Path, default=RESULTADOS)
    parser.add_argument("--epocas", type=int, default=5)
    parser.add_argument("--lote", type=int, default=8)
    parser.add_argument("--taxa", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epocas < 1 or args.lote < 1 or not 0 < args.taxa < float("inf"):
        parser.error("Informe épocas, lote e taxa de aprendizado maiores que zero.")
    treinar(args)


if __name__ == "__main__":
    main()
