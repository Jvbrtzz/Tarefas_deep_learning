import argparse
import csv
import json
from pathlib import Path

from preparar_dataset import CLASSES, DATASET, carregar_dataset, normalizar_texto
from prever import RESULTADOS, carregar_modelo, prever

DATASET_PARES = Path(__file__).with_name("dataset_pares.csv")


def carregar_pares(caminho, dataset_base):
    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        if not {"id_par", *CLASSES}.issubset(leitor.fieldnames or []):
            raise ValueError("O CSV de pares deve ter as colunas id_par, positivo e negativo.")
        pares = list(leitor)

    base = carregar_dataset(dataset_base)
    textos_base = {linha["texto"].casefold() for grupo in base.values() for linha in grupo}
    textos_pares = [normalizar_texto(par[classe] or "").casefold() for par in pares for classe in CLASSES]
    ids = [par["id_par"] for par in pares]
    if not pares or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Informe pelo menos um par e use IDs preenchidos e únicos.")
    if not all(textos_pares) or len(set(textos_pares)) != len(textos_pares):
        raise ValueError("As frases de desafio devem ser preenchidas e únicas.")
    if textos_base.intersection(textos_pares):
        raise ValueError("Uma frase de desafio já está no dataset principal.")
    if len(textos_base) + len(textos_pares) > 100:
        raise ValueError("O dataset principal e o desafio devem somar até 100 frases.")
    return pares


def avaliar_pares(modelo, tokenizador, pares):
    frases = (par[classe] for par in pares for classe in CLASSES)
    return pontuar_pares(pares, prever(modelo, tokenizador, frases))


def pontuar_pares(pares, previsoes):
    previsoes = iter(previsoes)
    linhas = []

    for par in pares:
        linha = {"id_par": par["id_par"]}
        acertos = 0
        for classe in CLASSES:
            resultado = next(previsoes)
            linha[f"frase_{classe}"] = par[classe]
            linha[f"previsao_{classe}"] = resultado["previsao"]
            linha[f"pontuacao_{classe}"] = resultado["probabilidade"]
            pontuacao = resultado["probabilidade"]
            if resultado["previsao"] == "negativo":
                pontuacao = 1 - pontuacao
            linha[f"score_positivo_frase_{classe}"] = round(pontuacao, 6)
            acertos += resultado["previsao"] == classe
        linha["frases_corretas"] = acertos
        linha["par_correto"] = int(acertos == len(CLASSES))
        linha["ordem_correta"] = int(linha["score_positivo_frase_positivo"] > linha["score_positivo_frase_negativo"])
        linhas.append(linha)

    acertos_pares = sum(linha["par_correto"] for linha in linhas)
    acertos_frases = sum(linha["frases_corretas"] for linha in linhas)
    acertos_ordem = sum(linha["ordem_correta"] for linha in linhas)
    total_frases = len(linhas) * len(CLASSES)
    metricas = {
        "pares": {"total": len(linhas), "acertos": acertos_pares, "acuracia": acertos_pares / len(linhas)},
        "frases": {"total": total_frases, "acertos": acertos_frases, "acuracia": acertos_frases / total_frases},
        "ordenacao": {"total": len(linhas), "acertos": acertos_ordem, "acuracia": acertos_ordem / len(linhas)},
    }
    return metricas, linhas


def salvar_csv(caminho, linhas):
    with caminho.open("w", encoding="utf-8-sig", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def salvar_pares(saida, metricas, linhas, nome="pares"):
    saida.mkdir(parents=True, exist_ok=True)
    (saida / f"metricas_{nome}.json").write_text(json.dumps(metricas, indent=2) + "\n", encoding="utf-8")
    salvar_csv(saida / f"previsoes_{nome}.csv", linhas)


def main():
    parser = argparse.ArgumentParser(description="Avalia um modelo salvo em pares de frases contrastantes.")
    parser.add_argument("--pares", type=Path, default=DATASET_PARES)
    parser.add_argument("--dataset-base", type=Path, default=DATASET)
    parser.add_argument("--modelo", type=Path, default=RESULTADOS / "modelo")
    parser.add_argument("--saida", type=Path, default=RESULTADOS)
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    try:
        pares = carregar_pares(args.pares, args.dataset_base)
        modelo, tokenizador = carregar_modelo(args.modelo, args.dispositivo)
        metricas, linhas = avaliar_pares(modelo, tokenizador, pares)
        salvar_pares(args.saida, metricas, linhas)
    except (ValueError, OSError) as erro:
        parser.error(str(erro))

    for grupo, resumo in metricas.items():
        print(f"{grupo.capitalize()} | {resumo['acertos']}/{resumo['total']} corretos ({resumo['acuracia']:.0%})")


if __name__ == "__main__":
    main()
