import numpy as np

GENDER_MAP = {"Male": 0, "Female": 1, "Other": 2}
GENRE_MAP = {"Casual": 0, "FPS": 1, "RPG": 2}
STRESS_MAP = {"Low": 0, "Medium": 1, "High": 2}


def classificar_nota(nota: float) -> int:
    if nota < 50:
        return 0
    elif nota < 75:
        return 1
    return 2


def construir_matriz(df) -> np.ndarray:
    genre = df["gaming_genre"].map(GENRE_MAP)
    stress = df["stress_level"].map(STRESS_MAP)
    gender = df["gender"].map(GENDER_MAP)
    return np.column_stack(
        [
            df["gaming_hours"].to_numpy(dtype=np.float64),
            df["study_hours"].to_numpy(dtype=np.float64),
            df["sleep_hours"].to_numpy(dtype=np.float64),
            df["attendance"].to_numpy(dtype=np.float64),
            df["social_activity"].to_numpy(dtype=np.float64),
            df["addiction_score"].to_numpy(dtype=np.float64),
            genre.to_numpy(dtype=np.float64),
            stress.to_numpy(dtype=np.float64),
            gender.to_numpy(dtype=np.float64),
        ]
    )


def vetor_estudante(
    gaming_hours,
    study_hours,
    sleep_hours,
    attendance,
    social_activity,
    addiction_score,
    gaming_genre,
    stress_level,
    gender,
) -> np.ndarray:
    """Monta o vetor (1, 9) de um único estudante a partir de dados brutos."""
    return np.array(
        [
            [
                gaming_hours,
                study_hours,
                sleep_hours,
                attendance,
                social_activity,
                addiction_score,
                GENRE_MAP[gaming_genre],
                STRESS_MAP[stress_level],
                GENDER_MAP[gender],
            ]
        ],
        dtype=np.float64,
    )


class RedeNeuralNumPy:
    def __init__(self, n_entrada: int = 9, n_oculta: int = 16, n_saida: int = 3, seed: int = 42):
        self.n_entrada = n_entrada
        self.n_oculta = n_oculta
        self.n_saida = n_saida
        self.seed = seed
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.X_min = None
        self.X_max = None

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_deriv(z):
        return (z > 0).astype(np.float64)

    @staticmethod
    def softmax(z):
        exp_z = np.exp(z - z.max(axis=1, keepdims=True)) 
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def _normalizar(self, X):
        return (X - self.X_min) / (self.X_max - self.X_min + 1e-8)

    def _forward_completo(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = self.softmax(Z2)
        return Z1, A1, Z2, A2

    def forward(self, X_norm):
        _, _, _, A2 = self._forward_completo(X_norm)
        return A2

    def predict_proba(self, X_raw):
        X_norm = self._normalizar(np.asarray(X_raw, dtype=np.float64))
        return self.forward(X_norm)

    # ----------------------- Treino --------------------------
    def fit(self, X_raw, y_labels, epocas: int = 300, learning_rate: float = 0.05,
            batch_size: int = 64, hiperbolico: bool = True):
        X_raw = np.asarray(X_raw, dtype=np.float64)
        y_labels = np.asarray(y_labels, dtype=int)

        self.X_min = X_raw.min(axis=0)
        self.X_max = X_raw.max(axis=0)
        X_norm = self._normalizar(X_raw)
        y_onehot = np.eye(self.n_saida)[y_labels]

        rng = np.random.default_rng(self.seed)
        self.W1 = rng.standard_normal((self.n_entrada, self.n_oculta)) * np.sqrt(2.0 / self.n_entrada)
        self.b1 = np.zeros((1, self.n_oculta))
        self.W2 = rng.standard_normal((self.n_oculta, self.n_saida)) * np.sqrt(2.0 / self.n_oculta)
        self.b2 = np.zeros((1, self.n_saida))

        N = len(X_norm)
        for epoca in range(epocas):
            perm = rng.permutation(N)
            X_sh, y_sh = X_norm[perm], y_onehot[perm]
            for i in range(0, N, batch_size):
                Xb = X_sh[i:i + batch_size]
                yb = y_sh[i:i + batch_size]
                Z1, A1, _, A2 = self._forward_completo(Xb)
                self._backward(Xb, yb, Z1, A1, A2, learning_rate)

            if hiperbolico and (epoca + 1) % 50 == 0:
                _, _, _, A2_full = self._forward_completo(X_norm)
                loss = self._cross_entropy(A2_full, y_onehot)
                print(f"  Época {epoca + 1:3d}/{epocas} | Loss: {loss:.4f}")
        return self

    def _backward(self, X, y_true, Z1, A1, A2, lr):
        N = X.shape[0]
        dZ2 = (A2 - y_true) / N
        dW2 = A1.T @ dZ2
        db2 = dZ2.sum(axis=0, keepdims=True)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self._relu_deriv(Z1)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0, keepdims=True)

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    @staticmethod
    def _cross_entropy(y_pred, y_true):
        N = y_true.shape[0]
        return -np.sum(y_true * np.log(y_pred + 1e-8)) / N
