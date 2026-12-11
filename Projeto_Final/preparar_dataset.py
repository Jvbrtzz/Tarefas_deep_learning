import csv
import unicodedata
from collections import Counter
from pathlib import Path

DATASET = Path(__file__).with_name("dataset.csv")
PARTICOES = ("treino", "validacao", "teste")
CLASSES = ("positivo", "negativo")


def normalizar_texto(texto):
    return " ".join(unicodedata.normalize("NFC", texto).split())


def carregar_dataset(caminho=DATASET):
    dados = {particao: [] for particao in PARTICOES}
    textos, ids = set(), set()

    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            linha["texto"] = normalizar_texto(linha["texto"])
            chave = linha["texto"].casefold()
            if not chave or chave in textos or linha["id"] in ids:
                raise ValueError(f"Texto vazio ou registro duplicado no ID {linha['id']}.")
            if linha["sentimento"] not in CLASSES or linha["particao"] not in dados:
                raise ValueError(f"Rótulo ou partição inválida no ID {linha['id']}.")

            textos.add(chave)
            ids.add(linha["id"])
            dados[linha["particao"]].append(linha)

    if not 1 <= len(ids) <= 100:
        raise ValueError("O dataset deve ter de 1 a 100 exemplos.")
    return dados


if __name__ == "__main__":
    for particao, exemplos in carregar_dataset().items():
        contagem = Counter(exemplo["sentimento"] for exemplo in exemplos)
        print(f"{particao:9} {len(exemplos):2} frases | "
              f"{contagem['positivo']} positivas / {contagem['negativo']} negativas")
