import time
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.tree import _tree

# RedeNeuralNumPy precisa estar importável para o joblib.load() reconstruir o objeto
from rede_neural import RedeNeuralNumPy, vetor_estudante
from regra_fixa import classificar_regra

app = FastAPI(
    title="PredictAPI - Gaming Academic Performance",
    description="API de decisão com ML: classificação, regra fixa, cluster, forecast, explicação e comparação.",
    version="1.0.0",
)

CLASS_NAMES = ["Baixo (0-49)", "Medio (50-74)", "Alto (75-100)"]

NUMERIC_FEATURES = [
    "gaming_hours",
    "study_hours",
    "sleep_hours",
    "attendance",
    "social_activity",
    "addiction_score",
]
CATEGORICAL_FEATURES = ["gender", "gaming_genre", "stress_level"]

try:
    modelo_rf = joblib.load("modelo_random_forest.pkl")
    modelo_dt = joblib.load("modelo_decision_tree.pkl")
    modelo_km = joblib.load("modelo_kmeans.pkl")
    modelo_nn = joblib.load("modelo_rede_neural.pkl")
    modelo_reg = joblib.load("modelo_regressao.pkl")
    info_modelos = joblib.load("info_modelos.pkl")
except FileNotFoundError as exc:
    raise RuntimeError(
        "Modelos .pkl não encontrados. Rode 'python train.py' antes de iniciar a API."
    ) from exc

PERFIS_CLUSTERS = info_modelos.get("perfis_clusters", {})

class Estudante(BaseModel):
    """Dados de entrada de um estudante para os modelos."""

    gaming_hours: float = Field(..., ge=0, le=24, description="Horas de jogo por dia")
    study_hours: float = Field(..., ge=0, le=24, description="Horas de estudo por dia")
    sleep_hours: float = Field(..., ge=0, le=24, description="Horas de sono por dia")
    attendance: float = Field(..., ge=0, le=100, description="% de presença nas aulas")
    social_activity: float = Field(..., ge=0, description="Nível de atividade social")
    addiction_score: float = Field(..., ge=0, description="Score de vício em jogos")
    gender: Literal["Male", "Female", "Other"] = Field(..., description="Gênero do estudante")
    gaming_genre: Literal["Casual", "FPS", "RPG"] = Field(..., description="Gênero de jogo preferido")
    stress_level: Literal["Low", "Medium", "High"] = Field(..., description="Nível de estresse")

    model_config = {
        "json_schema_extra": {
            "example": {
                "gaming_hours": 3.0,
                "study_hours": 6.0,
                "sleep_hours": 7.5,
                "attendance": 88.0,
                "social_activity": 3.0,
                "addiction_score": 7.0,
                "gender": "Female",
                "gaming_genre": "Casual",
                "stress_level": "Low",
            }
        }
    }

    def to_dataframe(self) -> pd.DataFrame:
        dados = {col: [getattr(self, col)] for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
        return pd.DataFrame(dados)


class PredictResponse(BaseModel):
    classe_prevista: str
    probabilidades: dict[str, float]


class RuleResponse(BaseModel):
    classe_prevista: str
    regra_aplicada: str
    metodo: str = "regra fixa (sem ML)"


class ClusterResponse(BaseModel):
    cluster: int
    perfil: str


class ForecastResponse(BaseModel):
    nota_prevista: float
    classe_estimada: str


class ExplainResponse(BaseModel):
    classe_prevista: str
    regras: list[str]


class ModelPrediction(BaseModel):
    modelo: str
    classe_prevista: str
    probabilidades: dict[str, float]
    acuracia_teste: float | None = None
    tempo_ms: float | None = None


class CompareResponse(BaseModel):
    rede_neural_numpy: ModelPrediction
    random_forest: ModelPrediction
    concordam: bool
    mais_preciso: str
    mais_rapido: str


def _classe_da_nota(nota: float) -> str:
    if nota < 50:
        return CLASS_NAMES[0]
    elif nota < 75:
        return CLASS_NAMES[1]
    return CLASS_NAMES[2]


@app.post("/predict", response_model=PredictResponse)
def predict(estudante: Estudante):
    X = estudante.to_dataframe()
    probas = modelo_rf.predict_proba(X)[0]
    idx = int(probas.argmax())

    probabilidades = {
        CLASS_NAMES[int(classe)]: round(float(prob), 4)
        for classe, prob in zip(modelo_rf.classes_, probas)
    }
    return PredictResponse(
        classe_prevista=CLASS_NAMES[int(modelo_rf.classes_[idx])],
        probabilidades=probabilidades,
    )


# REGRA FIXA 
@app.post("/predict-rule", response_model=RuleResponse)
def predict_rule(estudante: Estudante):
    """Classifica o aluno por uma heurística fixa, sem ML (para comparar com /predict)."""
    classe_idx, regra = classificar_regra(
        estudante.gaming_hours,
        estudante.study_hours,
        estudante.attendance,
        estudante.addiction_score,
    )
    return RuleResponse(classe_prevista=CLASS_NAMES[classe_idx], regra_aplicada=regra)


# cluster — KMeans 
@app.post("/cluster", response_model=ClusterResponse)
def cluster(estudante: Estudante):
    """Retorna o segmento (cluster) e o perfil descritivo do aluno."""
    cluster_id = int(modelo_km.predict(estudante.to_dataframe())[0])
    perfil = PERFIS_CLUSTERS.get(cluster_id, PERFIS_CLUSTERS.get(str(cluster_id), f"Cluster {cluster_id}"))
    return ClusterResponse(cluster=cluster_id, perfil=perfil)


# forecast — Regressão 
@app.post("/forecast", response_model=ForecastResponse)
def forecast(estudante: Estudante):
    nota = float(modelo_reg.predict(estudante.to_dataframe())[0])
    nota = max(0.0, min(100.0, nota))  
    return ForecastResponse(
        nota_prevista=round(nota, 2),
        classe_estimada=_classe_da_nota(nota),
    )


# explain — DecisionTree 
def _extrair_caminho_decisao(pipeline, X: pd.DataFrame) -> tuple[int, list[str]]:
    preprocessador = pipeline.named_steps["preprocessador"]
    arvore = pipeline.named_steps["modelo"]

    nomes_features = list(preprocessador.get_feature_names_out())
    X_transformado = preprocessador.transform(X)

    tree_ = arvore.tree_
    no = 0  # raiz
    regras: list[str] = []

    while tree_.children_left[no] != _tree.TREE_LEAF:
        feature_idx = tree_.feature[no]
        limiar = tree_.threshold[no]
        nome = nomes_features[feature_idx]
        valor = X_transformado[0, feature_idx]

        if valor <= limiar:
            regras.append(f"{nome} <= {limiar:.2f} (valor={valor:.2f})")
            no = tree_.children_left[no]
        else:
            regras.append(f"{nome} > {limiar:.2f} (valor={valor:.2f})")
            no = tree_.children_right[no]

    classe_idx = int(arvore.classes_[tree_.value[no][0].argmax()])
    return classe_idx, regras


@app.post("/explain", response_model=ExplainResponse)
def explain(estudante: Estudante):
    X = estudante.to_dataframe()
    classe_idx, regras = _extrair_caminho_decisao(modelo_dt, X)
    return ExplainResponse(classe_prevista=CLASS_NAMES[classe_idx], regras=regras)


# compare-models — Rede Neural vs RandomForest
@app.post("/compare-models", response_model=CompareResponse)
def compare_models(estudante: Estudante):
    """Roda os dois modelos sobre o mesmo aluno: predição lado a lado + acurácia + tempo."""
    acc_rf = info_modelos["modelos"]["random_forest"]["acuracia"]
    acc_nn = info_modelos["modelos"]["rede_neural"]["acuracia"]

    # RandomForest 
    X_df = estudante.to_dataframe()
    t0 = time.perf_counter()
    rf_probas = modelo_rf.predict_proba(X_df)[0]
    rf_ms = (time.perf_counter() - t0) * 1000
    rf_classe_label = int(modelo_rf.classes_[rf_probas.argmax()])
    rf_resultado = ModelPrediction(
        modelo="RandomForestClassifier",
        classe_prevista=CLASS_NAMES[rf_classe_label],
        probabilidades={
            CLASS_NAMES[int(c)]: round(float(p), 4) for c, p in zip(modelo_rf.classes_, rf_probas)
        },
        acuracia_teste=acc_rf,
        tempo_ms=round(rf_ms, 4),
    )

    # Rede Neural 
    X_nn = vetor_estudante(
        estudante.gaming_hours,
        estudante.study_hours,
        estudante.sleep_hours,
        estudante.attendance,
        estudante.social_activity,
        estudante.addiction_score,
        estudante.gaming_genre,
        estudante.stress_level,
        estudante.gender,
    )
    t0 = time.perf_counter()
    nn_probas = modelo_nn.predict_proba(X_nn)[0]
    nn_ms = (time.perf_counter() - t0) * 1000
    nn_classe_label = int(nn_probas.argmax())
    nn_resultado = ModelPrediction(
        modelo="Rede Neural (NumPy)",
        classe_prevista=CLASS_NAMES[nn_classe_label],
        probabilidades={CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(nn_probas)},
        acuracia_teste=acc_nn,
        tempo_ms=round(nn_ms, 4),
    )

    mais_preciso = "Rede Neural (NumPy)" if acc_nn > acc_rf else "RandomForestClassifier"
    mais_rapido = "Rede Neural (NumPy)" if nn_ms < rf_ms else "RandomForestClassifier"

    return CompareResponse(
        rede_neural_numpy=nn_resultado,
        random_forest=rf_resultado,
        concordam=(nn_classe_label == rf_classe_label),
        mais_preciso=mais_preciso,
        mais_rapido=mais_rapido,
    )


# model-info 
@app.get("/model-info")
def model_info():
    return info_modelos


@app.get("/")
def root():
    return {
        "mensagem": "PredictAPI - Gaming Academic Performance",
        "endpoints": [
            "/predict",
            "/predict-rule",
            "/cluster",
            "/forecast",
            "/explain",
            "/compare-models",
            "/model-info",
            "/docs",
        ],
    }
