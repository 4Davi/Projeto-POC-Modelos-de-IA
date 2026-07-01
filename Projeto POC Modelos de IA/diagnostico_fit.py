import joblib
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from train import carregar_dados, DATA_PATH, RANDOM_STATE
from rede_neural import construir_matriz

X, y, y_num = carregar_dados(DATA_PATH)
X_tr, X_te, y_tr, y_te, yn_tr, yn_te = train_test_split(
    X, y, y_num, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

rf  = joblib.load("modelo_random_forest.pkl")
dt  = joblib.load("modelo_decision_tree.pkl")
nn  = joblib.load("modelo_rede_neural.pkl")
reg = joblib.load("modelo_regressao.pkl")

def acc(m, X, y): return accuracy_score(y, m.predict(X))

print(f"{'Modelo':<28}{'TREINO':>10}{'TESTE':>10}{'GAP':>10}")
print("-" * 58)
for nome, m in [("RandomForest (classif.)", rf), ("DecisionTree", dt)]:
    a_tr, a_te = acc(m, X_tr, y_tr), acc(m, X_te, y_te)
    print(f"{nome:<28}{a_tr*100:>9.2f}%{a_te*100:>9.2f}%{(a_tr-a_te)*100:>9.2f}pp")

nn_tr = accuracy_score(y_tr, nn.predict_proba(construir_matriz(X_tr)).argmax(axis=1))
nn_te = accuracy_score(y_te, nn.predict_proba(construir_matriz(X_te)).argmax(axis=1))
print(f"{'Rede Neural (NumPy)':<28}{nn_tr*100:>9.2f}%{nn_te*100:>9.2f}%{(nn_tr-nn_te)*100:>9.2f}pp")

r2_tr = r2_score(yn_tr, reg.predict(X_tr))
r2_te = r2_score(yn_te, reg.predict(X_te))
print(f"\n{'Regressao (R2)':<28}{r2_tr:>10.3f}{r2_te:>10.3f}{r2_tr-r2_te:>10.3f}")
