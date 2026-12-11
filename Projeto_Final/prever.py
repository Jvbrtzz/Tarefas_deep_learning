import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForSequenceClassification

from preparar_dataset import normalizar_texto

RESULTADOS = Path(__file__).with_name("resultados")


def escolher_dispositivo(nome):
    if nome == "auto":
        nome = "cuda" if torch.cuda.is_available() else "cpu"
    if nome == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA indisponível. Use --dispositivo cpu.")
    return torch.device(nome)


def tokenizar(tokenizador, textos, dispositivo):
    return tokenizador(textos, padding=True, truncation=True, return_tensors="pt").to(dispositivo)


@torch.inference_mode()
def prever(modelo, tokenizador, textos, lote=16):
    if lote < 1:
        raise ValueError("O lote deve ser maior que zero.")
    modelo.eval()
    origem = iter(textos)
    while grupo := list(islice(origem, lote)):
        frases = [normalizar_texto(texto) for texto in grupo]
        if not all(frases):
            raise ValueError("Informe textos não vazios.")
        entradas = tokenizar(tokenizador, frases, modelo.device)
        probabilidades = modelo(**entradas).logits.softmax(dim=-1).cpu()
        pontuacoes, classes = probabilidades.max(dim=-1)
        for texto, pontuacao, classe in zip(grupo, pontuacoes, classes):
            yield {
                "texto": texto,
                "previsao": modelo.config.id2label[classe.item()],
                "probabilidade": round(pontuacao.item(), 6),
            }


def carregar_modelo(caminho, dispositivo="auto"):
    if not (caminho / "model.safetensors").is_file():
        raise ValueError(f"Modelo treinado ausente em {caminho}. Rode treinar.py ou informe --modelo.")
    tokenizador = AutoTokenizer.from_pretrained(caminho, local_files_only=True)
    modelo = BertForSequenceClassification.from_pretrained(caminho, local_files_only=True)
    return modelo.to(escolher_dispositivo(dispositivo)), tokenizador


def imprimir_previsoes(modelo, tokenizador, textos, lote):
    for resultado in prever(modelo, tokenizador, textos, lote):
        print(json.dumps(resultado, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Classifica avaliações de restaurantes.")
    parser.add_argument("textos", nargs="*", help="Uma ou mais avaliações entre aspas.")
    parser.add_argument("--arquivo", type=Path, help="Arquivo UTF-8 com uma avaliação por linha.")
    parser.add_argument("--modelo", type=Path, default=RESULTADOS / "modelo")
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lote", type=int, default=16)
    args = parser.parse_args()
    if bool(args.textos) == bool(args.arquivo):
        parser.error("Informe avaliações como argumentos ou use --arquivo.")

    try:
        modelo, tokenizador = carregar_modelo(args.modelo, args.dispositivo)
        if args.arquivo:
            with args.arquivo.open(encoding="utf-8-sig") as arquivo:
                textos = (linha.rstrip("\r\n") for linha in arquivo if linha.strip())
                imprimir_previsoes(modelo, tokenizador, textos, args.lote)
        else:
            imprimir_previsoes(modelo, tokenizador, args.textos, args.lote)
    except (ValueError, OSError) as erro:
        parser.error(str(erro))


if __name__ == "__main__":
    main()
