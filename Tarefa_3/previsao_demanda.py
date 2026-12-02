
# Imports necessários
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow import keras


# Configurações
JANELA = 24
EPOCAS = 30
BATCH_SIZE = 128

saida = Path("resultados")
saida.mkdir(parents=True, exist_ok=True)

# Carregar os dados e criar um índice horário
arquivo_dados = Path(__file__).parent / "dados" / "hour.csv"
dados = pd.read_csv(arquivo_dados)
dados.index = (
    pd.to_datetime(dados["dteday"])
    + pd.to_timedelta(dados["hr"], unit="h")
)
dados = dados.sort_index()


# 1. Preparar os dados
colunas = [
    "cnt", "temp", "atemp", "hum",
    "windspeed", "weathersit", "holiday", "workingday"
]

entradas = dados[colunas].copy()

# Representação cíclica do tempo
for nome, numero, periodo in [
    ("hora", dados.index.hour, 24),
    ("dia", dados.index.dayofweek, 7)
]:
    angulo = 2 * np.pi * numero / periodo
    entradas[f"{nome}_seno"] = np.sin(angulo)
    entradas[f"{nome}_cosseno"] = np.cos(angulo)


# 2. Separar os períodos cronologicamente
fim_treino = int(len(dados) * 0.70)
inicio_teste = int(len(dados) * 0.85)

# Normalizar usando somente o treino
escala = StandardScaler()
escala.fit(entradas.iloc[:fim_treino].dropna())

valores = escala.transform(entradas).astype("float32")


# 3. Criar janelas temporais
janelas, alvos = [], []

horas_validas = entradas.notna().all(axis=1).to_numpy()

for i in range(JANELA, len(dados)):
    if horas_validas[i-JANELA:i+1].all():
        janelas.append(valores[i-JANELA:i])
        alvos.append(i)

X = np.asarray(janelas, dtype="float32")
alvos = np.asarray(alvos)

# Prever cnt da próxima hora
y = valores[alvos, :1]

# Separar treino, validação e teste
treino = alvos < fim_treino
validacao = (alvos >= fim_treino) & (alvos < inicio_teste)
teste = alvos >= inicio_teste

if not (treino.any() and validacao.any() and teste.any()):
    raise ValueError("Não existem janelas suficientes para os três conjuntos.")


# 4. Treinar e comparar as três redes
resultados = []
previsoes = pd.DataFrame(
    {"Real": dados["cnt"].iloc[alvos[teste]].to_numpy()},
    index=dados.index[alvos[teste]]
)

parametros = {}

for camada in [
    keras.layers.SimpleRNN,
    keras.layers.LSTM,
    keras.layers.GRU
]:

    nome = camada.__name__
    print(f"\nTreinando {nome}...")

    keras.utils.set_random_seed(42)

    modelo = keras.Sequential([
        keras.Input(shape=(JANELA, X.shape[2])),
        camada(32),
        keras.layers.Dense(1)
    ])

    modelo.compile(
        optimizer="adam",
        loss="mse"
    )
    modelo.fit(
        X[treino], y[treino],                         # Dados e respostas usados para treinar o modelo
        validation_data=(X[validacao], y[validacao]), # Dados separados para avaliar o aprendizado durante o treino
        epochs=EPOCAS,                                # Número máximo de vezes que o modelo percorre os dados de treino
        batch_size=BATCH_SIZE,                        # Quantidade de exemplos processados antes de atualizar os pesos
        shuffle=False,                                # Não embaralha os exemplos; mantém a ordem cronológica
        verbose=0,                                    # Não exibe detalhes do treinamento no console
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",                   # Acompanha o erro nos dados de validação
                patience=3,                            # Espera 3 épocas sem melhora antes de interromper
                restore_best_weights=True              # Recupera os pesos da época com melhor resultado
            )
        ]
    )
    
    # Fazer previsões
    pred = modelo.predict(X[teste], verbose=0)  # Gera as previsões usando os dados de teste

    # Recuperar a escala original
    pred = pred * escala.scale_[0] + escala.mean_[0]  # Desfaz a normalização para voltar à quantidade real de bicicletas
    pred = np.maximum(0, pred.ravel())                # Transforma o resultado em vetor e impede previsões negativas

    previsoes[nome] = pred                            # Armazena as previsões do modelo na tabela
    parametros[nome] = modelo.count_params()          # Conta quantos parâmetros o modelo possui

    # Avaliar
    mae = mean_absolute_error(previsoes["Real"], pred)  # Calcula o erro absoluto médio entre valores reais e previstos
    rmse = np.sqrt(mean_squared_error(previsoes["Real"], pred))  # Calcula a raiz do erro quadrático médio, penalizando mais erros grandes

    resultados.append([nome, mae, rmse, parametros[nome]])  # Guarda o nome, os erros e a quantidade de parâmetros para comparar os modelos


# 5. Mostrar os resultados
tabela = pd.DataFrame(
    resultados,
    columns=["Modelo", "MAE", "RMSE", "Parâmetros"]
).sort_values("MAE")

print("\nRESULTADOS:")
print(tabela.round(2).to_string(index=False))


# 6. Salvar resultados
tabela.to_csv(saida / "metricas.csv", index=False)
previsoes.to_csv(saida / "previsoes.csv", index_label="hora")


# 7. Gráfico comparativo
previsoes[
    ["Real", "SimpleRNN", "LSTM", "GRU"]
].iloc[:72].plot(
    title="Demanda real x previsões",
    ylabel="Aluguéis por hora",
    figsize=(12, 5)
)

plt.tight_layout()
plt.savefig(saida / "comparacao.png")
plt.close()
