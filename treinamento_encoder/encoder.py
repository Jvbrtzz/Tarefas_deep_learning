"""Análise de sentimento com um encoder Transformer.

Exemplos:
    python encoder.py "O atendimento foi excelente!"
    python encoder.py "Gostei" "Demorou muito" --batch-size 16
    Get-Content comentarios.txt | python encoder.py

O modelo é carregado somente uma vez e as frases são processadas em lotes, o que
permite reutilizar ``AnalisadorSentimento`` em uma API ou em um worker de fila.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODELO_PADRAO = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


@dataclass(frozen=True)
class Configuracao:
    """Parâmetros que podem mudar entre desenvolvimento e produção."""

    modelo: str = MODELO_PADRAO
    batch_size: int = 32
    max_length: int = 256
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size deve ser maior que zero.")
        if self.max_length <= 0:
            raise ValueError("max_length deve ser maior que zero.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device deve ser 'auto', 'cpu' ou 'cuda'.")


@dataclass(frozen=True)
class ResultadoSentimento:
    texto: str
    sentimento: str
    confianca: float
    probabilidades: dict[str, float]


class AnalisadorSentimento:
    """Serviço de inferência baseado em um encoder pré-treinado."""

    def __init__(self, config: Configuracao | None = None) -> None:
        self.config = config or Configuracao()
        self.device = self._selecionar_device(self.config.device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.modelo)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(
            self.config.modelo
        )
        self.modelo.to(self.device)
        self.modelo.eval()

        # Usa os nomes definidos pelo próprio modelo, sem assumir a ordem das classes.
        self.rotulos = {
            int(indice): self._normalizar_rotulo(rotulo)
            for indice, rotulo in self.modelo.config.id2label.items()
        }

    @staticmethod
    def _selecionar_device(device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA foi solicitada, mas não está disponível.")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(device)

    @staticmethod
    def _normalizar_rotulo(rotulo: str) -> str:
        traducoes = {
            "positive": "positivo",
            "negative": "negativo",
            "neutral": "neutro",
        }
        nome = rotulo.strip().lower()
        return traducoes.get(nome, nome)

    @staticmethod
    def _validar_textos(textos: Iterable[str]) -> list[str]:
        textos_validados = list(textos)
        if not textos_validados:
            raise ValueError("Informe pelo menos um texto para análise.")
        if any(not isinstance(texto, str) or not texto.strip() for texto in textos_validados):
            raise ValueError("Todos os textos devem ser strings não vazias.")
        return textos_validados

    @torch.inference_mode()
    def analisar(self, textos: Iterable[str]) -> list[ResultadoSentimento]:
        """Classifica textos preservando a ordem de entrada."""

        entradas = self._validar_textos(textos)
        resultados: list[ResultadoSentimento] = []

        for inicio in range(0, len(entradas), self.config.batch_size):
            lote = entradas[inicio : inicio + self.config.batch_size]
            tokens = self.tokenizer(
                lote,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            ).to(self.device)

            logits = self.modelo(**tokens).logits
            probabilidades = torch.softmax(logits, dim=-1).cpu()

            for texto, vetor in zip(lote, probabilidades):
                indice = int(torch.argmax(vetor).item())
                scores = {
                    self.rotulos.get(i, str(i)): round(float(score), 6)
                    for i, score in enumerate(vetor.tolist())
                }
                resultados.append(
                    ResultadoSentimento(
                        texto=texto,
                        sentimento=self.rotulos.get(indice, str(indice)),
                        confianca=round(float(vetor[indice]), 6),
                        probabilidades=scores,
                    )
                )

        return resultados


def _inteiro_positivo(nome: str, padrao: int) -> int:
    valor = int(os.getenv(nome, str(padrao)))
    if valor <= 0:
        raise ValueError(f"A variável {nome} deve ser maior que zero.")
    return valor


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analisa sentimentos com um encoder Transformer."
    )
    parser.add_argument(
        "textos",
        nargs="*",
        help="Textos a analisar. Sem argumentos, lê uma frase por linha da entrada padrão.",
    )
    parser.add_argument(
        "--modelo",
        default=os.getenv("SENTIMENT_MODEL", MODELO_PADRAO),
        help="Modelo compatível com AutoModelForSequenceClassification.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_inteiro_positivo("SENTIMENT_BATCH_SIZE", 32),
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=_inteiro_positivo("SENTIMENT_MAX_LENGTH", 256),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=os.getenv("SENTIMENT_DEVICE", "auto"),
    )
    return parser


def _ler_textos_entrada(textos: Sequence[str]) -> list[str]:
    if textos:
        return list(textos)

    import sys

    return [linha.strip() for linha in sys.stdin if linha.strip()]


def main() -> None:
    
    analisador = AnalisadorSentimento()
    resultados = analisador.analisar(["Gostei do atendimento", "Demorou muito"])
    print(resultados[0].sentimento)
    args = criar_parser().parse_args()
    textos = _ler_textos_entrada(args.textos)

    if not textos:
        raise SystemExit("Informe textos como argumentos ou pela entrada padrão.")

    analisador = AnalisadorSentimento(
        Configuracao(
            modelo=args.modelo,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=args.device,
        )
    )
    for resultado in analisador.analisar(textos):
        print(json.dumps(asdict(resultado), ensure_ascii=False))


if __name__ == "__main__":
    main()
