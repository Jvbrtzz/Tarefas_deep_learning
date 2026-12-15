import argparse
import json
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from avaliar_pares import DATASET_PARES, avaliar_pares, carregar_pares, pontuar_pares, salvar_csv, salvar_pares
from preparar_dataset import CLASSES, DATASET, carregar_dataset, normalizar_texto
from prever import RESULTADOS, carregar_modelo
from treinar import avaliar

NGRAMAS = (1, 2)
REGULARIZACAO = 1.0
SOLVER = "liblinear"
SEMENTE = 42


def treinar_baseline(exemplos):
    modelo = make_pipeline(
        TfidfVectorizer(ngram_range=NGRAMAS),
        LogisticRegression(C=REGULARIZACAO, solver=SOLVER, random_state=SEMENTE),
    )
    return modelo.fit([linha["texto"] for linha in exemplos], [linha["sentimento"] for linha in exemplos])


def prever_baseline(modelo, textos):
    textos = [normalizar_texto(texto) for texto in textos]
    for pontuacoes in modelo.predict_proba(textos):
        indice = pontuacoes.argmax()
        yield {"previsao": str(modelo.classes_[indice]), "probabilidade": float(pontuacoes[indice])}


def avaliar_teste_baseline(modelo, exemplos):
    previsoes = prever_baseline(modelo, [linha["texto"] for linha in exemplos])
    linhas = [{**linha, **previsao} for linha, previsao in zip(exemplos, previsoes, strict=True)]
    reais = [linha["sentimento"] for linha in linhas]
    previstos = [linha["previsao"] for linha in linhas]
    return {
        "exemplos": len(linhas),
        "acuracia": accuracy_score(reais, previstos),
        "f1_macro": f1_score(reais, previstos, labels=CLASSES, average="macro", zero_division=0),
        "ordem_das_classes": CLASSES,
        "matriz_confusao": confusion_matrix(reais, previstos, labels=CLASSES).tolist(),
    }, linhas


def comparar(args):
    dados = carregar_dataset(args.dataset_base)
    pares = carregar_pares(args.pares, args.dataset_base)
    baseline = treinar_baseline(dados["treino"])
    teste_baseline, linhas_teste = avaliar_teste_baseline(baseline, dados["teste"])
    frases_pares = (par[classe] for par in pares for classe in CLASSES)
    pares_baseline, linhas_baseline = pontuar_pares(pares, prever_baseline(baseline, frases_pares))

    modelo, tokenizador = carregar_modelo(args.modelo, args.dispositivo)
    teste_bert, _ = avaliar(modelo, tokenizador, dados["teste"], lote=8)
    pares_bert, linhas_bert = avaliar_pares(modelo, tokenizador, pares)

    comparacao = {
        "configuracao_baseline": {
            "ngramas": NGRAMAS, "C": REGULARIZACAO, "solver": SOLVER,
            "seed": SEMENTE, "scikit_learn": sklearn.__version__, "frases_treino": len(dados["treino"]),
        },
        "bertimbau": {"teste": teste_bert, "desafio": pares_bert},
        "tfidf_regressao_logistica": {"teste": teste_baseline, "desafio": pares_baseline},
    }
    salvar_pares(args.saida, pares_bert, linhas_bert)
    salvar_pares(args.saida, pares_baseline, linhas_baseline, nome="pares_baseline")
    salvar_csv(args.saida / "previsoes_teste_baseline.csv", linhas_teste)
    (args.saida / "comparacao_modelos.json").write_text(json.dumps(comparacao, indent=2) + "\n", encoding="utf-8")

    for nome, teste, desafio in [("BERTimbau", teste_bert, pares_bert), ("TF-IDF + regressão", teste_baseline, pares_baseline)]:
        print(f"{nome} | teste {teste['acuracia']:.2%}, F1 macro {teste['f1_macro']:.3f} | "
              f"pares corretos {desafio['pares']['acertos']}/{desafio['pares']['total']} | "
              f"ordenação {desafio['ordenacao']['acertos']}/{desafio['ordenacao']['total']}")


def main():
    parser = argparse.ArgumentParser(description="Compara o BERTimbau salvo com TF-IDF e regressão logística.")
    parser.add_argument("--dataset-base", type=Path, default=DATASET)
    parser.add_argument("--pares", type=Path, default=DATASET_PARES)
    parser.add_argument("--modelo", type=Path, default=RESULTADOS / "modelo")
    parser.add_argument("--saida", type=Path, default=RESULTADOS)
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        comparar(args)
    except (ValueError, OSError) as erro:
        parser.error(str(erro))


if __name__ == "__main__":
    main()
