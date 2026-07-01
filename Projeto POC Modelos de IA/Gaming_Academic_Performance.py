import numpy as np
import pandas as pd


df = pd.read_csv("Banco_de_dados.csv")


gender_map = {"Male": 0, "Female": 1, "Other": 2}
df["gender_enc"] = df["gender"].map(gender_map)

genre_map = {"Casual": 0, "FPS": 1, "RPG": 2}
df["genre_enc"] = df["gaming_genre"].map(genre_map)

stress_map = {"Low": 0, "Medium": 1, "High": 2}
df["stress_enc"] = df["stress_level"].map(stress_map)


features = [
    "gaming_hours",     # Horas jogando por dia
    "study_hours",      # Horas estudando por dia
    "sleep_hours",      # Horas dormindo
    "attendance",       # % de presença nas aulas
    "social_activity",  # Nível de atividade social
    "addiction_score",  # Score de vício em jogos
    "genre_enc",        # Gênero de jogo preferido
    "stress_enc",       # Nível de estresse
    "gender_enc",       # Gênero do estudante
]

X = df[features].values.astype(np.float64)

def classificar_nota(nota):
    if nota < 50:
        return 0  # Baixo
    elif nota < 75:
        return 1  # Médio
    else:
        return 2  # Alto

y_raw = df["grades"].apply(classificar_nota).values  


X_min = X.min(axis=0)
X_max = X.max(axis=0)
X_norm = (X - X_min) / (X_max - X_min + 1e-8)  

num_classes = 3
y_onehot = np.eye(num_classes)[y_raw]  # shape: (8000, 3)

np.random.seed(42)
indices = np.random.permutation(len(X_norm))
split = int(0.8 * len(X_norm))

X_train = X_norm[indices[:split]]   # 6400 amostras
X_test  = X_norm[indices[split:]]   # 1600 amostras
y_train = y_onehot[indices[:split]]
y_test  = y_onehot[indices[split:]]
y_test_labels = y_raw[indices[split:]]  


# ARQUITETURA DA REDE NEURAL 

n_entrada  = X_train.shape[1]  # 9 features
n_oculta   = 16                # neurônios na camada oculta
n_saida    = num_classes       # 3 classes

np.random.seed(42)
W1 = np.random.randn(n_entrada, n_oculta) * np.sqrt(2.0 / n_entrada)
b1 = np.zeros((1, n_oculta))

W2 = np.random.randn(n_oculta, n_saida) * np.sqrt(2.0 / n_oculta)
b2 = np.zeros((1, n_saida))


def relu(z):
    """ReLU: max(0, z) — ativa neurônios positivos"""
    return np.maximum(0, z)

def relu_derivada(z):
    """Derivada da ReLU para backpropagation"""
    return (z > 0).astype(np.float64)

def softmax(z):
    """Softmax: converte scores em probabilidades (soma = 1)"""
    exp_z = np.exp(z - z.max(axis=1, keepdims=True))  # estabilidade numérica
    return exp_z / exp_z.sum(axis=1, keepdims=True)


# FORWARD PASS (Predição)

def forward(X):
    """
    Passa os dados pela rede e retorna as probabilidades de cada classe.

    Fluxo:
      X (entrada) → Z1 = X·W1 + b1 → A1 = ReLU(Z1)
                  → Z2 = A1·W2 + b2 → A2 = Softmax(Z2) → saída
    """
    Z1 = X @ W1 + b1          # Combinação linear: (N, 9) @ (9, 16) = (N, 16)
    A1 = relu(Z1)              # Ativação ReLU
    Z2 = A1 @ W2 + b2          # (N, 16) @ (16, 3) = (N, 3)
    A2 = softmax(Z2)           # Probabilidades finais
    return Z1, A1, Z2, A2


# FUNÇÃO DE PERDA 
def cross_entropy(y_pred, y_true):
    """
    Mede o quão errada está a predição.
    Quanto menor, melhor.
    """
    N = y_true.shape[0]
    log_pred = np.log(y_pred + 1e-8)  # +1e-8 evita log(0)
    return -np.sum(y_true * log_pred) / N


# BACKWARD PASS (Aprendizado via Gradiente)
def backward(X, y_true, Z1, A1, A2, learning_rate):
    """
    Calcula os gradientes e atualiza os pesos para reduzir o erro.
    Utiliza a regra da cadeia (chain rule) do cálculo diferencial.
    """
    global W1, b1, W2, b2
    N = X.shape[0]

    # Gradiente da saída (Softmax + Cross-Entropy têm derivada simplificada)
    dZ2 = (A2 - y_true) / N             # (N, 3)

    # Gradientes da camada 2
    dW2 = A1.T @ dZ2                     # (16, 3)
    db2 = dZ2.sum(axis=0, keepdims=True) # (1, 3)

    # Propaga o erro para a camada oculta
    dA1 = dZ2 @ W2.T                     # (N, 16)
    dZ1 = dA1 * relu_derivada(Z1)        # (N, 16)

    # Gradientes da camada 1
    dW1 = X.T @ dZ1                      # (9, 16)
    db1 = dZ1.sum(axis=0, keepdims=True) # (1, 16)

    # Atualização dos pesos (Gradient Descent)
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1


# TREINAMENTO
epocas        = 300     # Quantas vezes o modelo vê os dados de treino
learning_rate = 0.05    # Tamanho do passo na atualização dos pesos
batch_size    = 64      # Quantidade de amostras por mini-lote (mini-batch)

historico_loss = []

print("Iniciando treinamento...\n")

for epoca in range(epocas):
    # Mini-batch: embaralha e treina em lotes pequenos
    perm = np.random.permutation(len(X_train))
    X_sh = X_train[perm]
    y_sh = y_train[perm]

    for i in range(0, len(X_sh), batch_size):
        Xb = X_sh[i:i + batch_size]
        yb = y_sh[i:i + batch_size]

        Z1, A1, Z2, A2 = forward(Xb)
        backward(Xb, yb, Z1, A1, A2, learning_rate)

    # Calcula a perda no conjunto de treino inteiro a cada época
    _, _, _, A2_full = forward(X_train)
    loss = cross_entropy(A2_full, y_train)
    historico_loss.append(loss)

    if (epoca + 1) % 50 == 0:
        print(f"  Época {epoca + 1:3d}/{epocas} | Loss: {loss:.4f}")


_, _, _, pred_probs = forward(X_test)
pred_classes = np.argmax(pred_probs, axis=1)

acuracia = np.mean(pred_classes == y_test_labels)
print(f"\nAcurácia no Teste: {acuracia * 100:.2f}%")

nomes_classes = ["Baixo (0-49)", "Médio (50-74)", "Alto (75-100)"]
print("\nMatriz de Confusão:")
print(f"{'':>15}", end="")
for nome in nomes_classes:
    print(f"{nome:>15}", end="")
print()

for i, nome_real in enumerate(nomes_classes):
    print(f"{nome_real:>15}", end="")
    for j in range(num_classes):
        count = np.sum((y_test_labels == i) & (pred_classes == j))
        print(f"{count:>15}", end="")
    print()


def prever_estudante(gaming_h, study_h, sleep_h, attendance,
                     social, addiction, genre, stress, gender):
    genre_val  = genre_map[genre]
    stress_val = stress_map[stress]
    gender_val = gender_map[gender]

    x_novo = np.array([[gaming_h, study_h, sleep_h, attendance,
                        social, addiction, genre_val, stress_val, gender_val]])

    x_norm = (x_novo - X_min) / (X_max - X_min + 1e-8)

    _, _, _, probs = forward(x_norm)
    classe = np.argmax(probs)

    labels = ["BAIXO (< 50)", "MÉDIO (50-74)", "ALTO (≥ 75)"]
    print(f"\n  Previsão de desempenho: {labels[classe]}")
    print(f"  Probabilidades:")
    for i, label in enumerate(labels):
        print(f"    {label}: {probs[0, i]*100:.1f}%")
    return classe


print("\n" + "="*55)
print("TOMADA DE DECISÃO — EXEMPLOS")
print("="*55)

print("\nEstudante A (muito jogo, pouco estudo):")
prever_estudante(
    gaming_h=8.0, study_h=1.5, sleep_h=5.0,
    attendance=60.0, social=1.0, addiction=18.0,
    genre="FPS", stress="High", gender="Male"
)

print("\nEstudante B (equilíbrio entre estudo e jogo):")
prever_estudante(
    gaming_h=3.0, study_h=6.0, sleep_h=7.5,
    attendance=88.0, social=3.0, addiction=7.0,
    genre="Casual", stress="Low", gender="Female"
)

print("\nEstudante C (dedicado aos estudos, quase sem jogo):")
prever_estudante(
    gaming_h=0.5, study_h=9.0, sleep_h=8.0,
    attendance=95.0, social=2.0, addiction=1.0,
    genre="Casual", stress="Low", gender="Other"
)