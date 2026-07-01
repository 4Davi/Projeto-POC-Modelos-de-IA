import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from rede_neural import RedeNeuralNumPy, construir_matriz
from regra_fixa import classificar_df

RANDOM_STATE = 42
DATA_PATH = "Banco_de_dados.csv"

NUMERIC_FEATURES = [
    "gaming_hours",
    "study_hours",
    "sleep_hours",
    "attendance",
    "social_activity",
    "addiction_score",
]
CATEGORICAL_FEATURES = ["gender", "gaming_genre", "stress_level"]
TARGET = "grades"

CLASS_NAMES = ["Baixo (0-49)", "Medio (50-74)", "Alto (75-100)"]


def classificar_nota(nota: float) -> int:
    if nota < 50:
        return 0  # Baixo
    elif nota < 75:
        return 1  # Médio
    else:
        return 2  # Alto


# CARREGAMENTO E PRÉ-PROCESSAMENTO
def carregar_dados(path: str):
    df = pd.read_csv(path)

    y = df[TARGET].apply(classificar_nota)          
    y_num = df[TARGET].clip(upper=100.0)            

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return X, y, y_num


def construir_preprocessador() -> ColumnTransformer:

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


# CLASSIFICADORES (RandomForest + DecisionTree)
def treinar_classificadores(X_train, X_test, y_train, y_test):

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessador", construir_preprocessador()),
            (
                "modelo",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print("\n=== RandomForestClassifier ===")
    print(f"Acurácia: {rf_acc * 100:.2f}%")
    print(classification_report(y_test, rf_pred, target_names=CLASS_NAMES, zero_division=0))

    dt_pipeline = Pipeline(
        steps=[
            ("preprocessador", construir_preprocessador()),
            (
                "modelo",
                DecisionTreeClassifier(
                    max_depth=5,  
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    dt_pipeline.fit(X_train, y_train)
    dt_pred = dt_pipeline.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)
    print("\n=== DecisionTreeClassifier ===")
    print(f"Acurácia: {dt_acc * 100:.2f}%")
    print(classification_report(y_test, dt_pred, target_names=CLASS_NAMES, zero_division=0))

    nomes_features = dt_pipeline.named_steps["preprocessador"].get_feature_names_out()
    regras = export_text(dt_pipeline.named_steps["modelo"], feature_names=list(nomes_features))
    print("\n--- Regras de decisão extraídas (DecisionTree) ---")
    print(regras)

    rf_metrics = {"tipo": "RandomForestClassifier", "acuracia": round(float(rf_acc), 4)}
    dt_metrics = {"tipo": "DecisionTreeClassifier", "acuracia": round(float(dt_acc), 4)}
    return rf_pipeline, dt_pipeline, rf_metrics, dt_metrics


# CLUSTERIZAÇÃO (KMeans) 
def treinar_kmeans(X_train, ynum_train, n_clusters: int = 3):
    km_pipeline = Pipeline(
        steps=[
            ("preprocessador", construir_preprocessador()),
            (
                "modelo",
                KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10),
            ),
        ]
    )
    km_pipeline.fit(X_train)
    labels = km_pipeline.named_steps["modelo"].labels_

    resumo = X_train.copy()
    resumo = resumo.assign(_cluster=labels, _grades=ynum_train.to_numpy())
    agreg = resumo.groupby("_cluster").agg(
        n=("_grades", "size"),
        nota_media=("_grades", "mean"),
        gaming_medio=("gaming_hours", "mean"),
        estudo_medio=("study_hours", "mean"),
    )

    rotulos = ["Risco / baixo desempenho", "Equilibrado / medio desempenho", "Dedicado / alto desempenho"]
    ordem = agreg["nota_media"].sort_values().index.tolist()
    perfis = {}
    for rank, cluster_id in enumerate(ordem):
        perfis[int(cluster_id)] = rotulos[rank] if rank < len(rotulos) else f"Cluster {cluster_id}"

    print("\n=== KMeans ===")
    for cluster_id in sorted(agreg.index):
        linha = agreg.loc[cluster_id]
        print(
            f"  Cluster {cluster_id} ({perfis[int(cluster_id)]}): "
            f"{int(linha['n'])} alunos | nota média {linha['nota_media']:.1f} | "
            f"jogo {linha['gaming_medio']:.1f}h | estudo {linha['estudo_medio']:.1f}h"
        )

    kmeans_info = {
        "tipo": "KMeans",
        "n_clusters": n_clusters,
        "tamanhos": {int(c): int(agreg.loc[c, "n"]) for c in agreg.index},
    }
    return km_pipeline, perfis, kmeans_info


# REGRESSÃO 
def treinar_regressao(X_train, X_test, ynum_train, ynum_test):
    reg_pipeline = Pipeline(
        steps=[
            ("preprocessador", construir_preprocessador()),
            (
                "modelo",
                RandomForestRegressor(
                    n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
        ]
    )
    reg_pipeline.fit(X_train, ynum_train)
    pred = reg_pipeline.predict(X_test)

    r2 = r2_score(ynum_test, pred)
    mae = mean_absolute_error(ynum_test, pred)
    rmse = float(np.sqrt(mean_squared_error(ynum_test, pred)))
    print("\n=== Regressão (RandomForestRegressor) ===")
    print(f"R²: {r2:.3f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    reg_metrics = {
        "tipo": "RandomForestRegressor",
        "r2": round(float(r2), 4),
        "mae": round(float(mae), 4),
        "rmse": round(rmse, 4),
    }
    return reg_pipeline, reg_metrics


# REDE NEURAL 
def treinar_rede_neural(X_train, X_test, y_train, y_test):
    print("\n=== Rede Neural (NumPy) ===")
    rede = RedeNeuralNumPy()
    rede.fit(construir_matriz(X_train), y_train.to_numpy(), verbose=True)

    pred = rede.predict_proba(construir_matriz(X_test)).argmax(axis=1)
    nn_acc = accuracy_score(y_test, pred)
    print(f"Acurácia: {nn_acc * 100:.2f}%")
    print(classification_report(y_test, pred, target_names=CLASS_NAMES, zero_division=0))

    nn_metrics = {"tipo": "RedeNeuralNumPy", "acuracia": round(float(nn_acc), 4)}
    return rede, nn_metrics


# REGRA FIXA 
def avaliar_regra_fixa(X_test, y_test):
    """Mede a acurácia da heurística sem treino, para comparar com o ML."""
    pred = classificar_df(X_test)
    acc = accuracy_score(y_test, pred)
    print("\n=== Regra Fixa (sem ML) ===")
    print(f"Acurácia: {acc * 100:.2f}%")
    return {"tipo": "Heuristica (regra fixa)", "acuracia": round(float(acc), 4)}


def montar_info(rf_m, dt_m, nn_m, reg_m, regra_m, kmeans_info, perfis):
    return {
        "features": {
            "numericas": NUMERIC_FEATURES,
            "categoricas": CATEGORICAL_FEATURES,
            "alvo": TARGET,
        },
        "classes": CLASS_NAMES,
        "modelos": {
            "random_forest": rf_m,
            "decision_tree": dt_m,
            "rede_neural": nn_m,
            "regressao": reg_m,
            "regra_fixa": regra_m,
            "kmeans": kmeans_info,
        },
        "perfis_clusters": perfis,
    }


def salvar_modelos(rf, dt, km, rede, reg, info):
    joblib.dump(rf, "modelo_random_forest.pkl")
    joblib.dump(dt, "modelo_decision_tree.pkl")
    joblib.dump(km, "modelo_kmeans.pkl")
    joblib.dump(rede, "modelo_rede_neural.pkl")
    joblib.dump(reg, "modelo_regressao.pkl")
    joblib.dump(info, "info_modelos.pkl")
    print("\nModelos salvos:")
    for nome in (
        "modelo_random_forest.pkl",
        "modelo_decision_tree.pkl",
        "modelo_kmeans.pkl",
        "modelo_rede_neural.pkl",
        "modelo_regressao.pkl",
        "info_modelos.pkl",
    ):
        print(f"  - {nome}")


def main():
    print("Carregando dados...")
    X, y, y_num = carregar_dados(DATA_PATH)

    X_train, X_test, y_train, y_test, ynum_train, ynum_test = train_test_split(
        X, y, y_num, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    rf, dt, rf_m, dt_m = treinar_classificadores(X_train, X_test, y_train, y_test)
    km, perfis, kmeans_info = treinar_kmeans(X_train, ynum_train)
    reg, reg_m = treinar_regressao(X_train, X_test, ynum_train, ynum_test)
    rede, nn_m = treinar_rede_neural(X_train, X_test, y_train, y_test)
    regra_m = avaliar_regra_fixa(X_test, y_test)

    info = montar_info(rf_m, dt_m, nn_m, reg_m, regra_m, kmeans_info, perfis)
    salvar_modelos(rf, dt, km, rede, reg, info)
    print("\nTreinamento concluído.")


if __name__ == "__main__":
    main()
