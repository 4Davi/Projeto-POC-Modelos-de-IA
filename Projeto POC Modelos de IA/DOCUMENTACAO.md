# APERTE CTRL + SHIFT + V PARA FORMATO DE DOCUMENTAÇÃO
# PredictAPI — Documentação Completa do Projeto

> API de decisão com Machine Learning que prevê o **desempenho acadêmico** de estudantes
> a partir de seus hábitos de jogo, estudo e vida. Projeto final da disciplina de IA.

---

## Índice

1. [Visão geral e cenário](#1-visão-geral-e-cenário)
2. [O dataset](#2-o-dataset)
3. [Estrutura de arquivos](#3-estrutura-de-arquivos)
4. [Conceitos de ML usados](#4-conceitos-de-ml-usados)
5. [Fluxo do projeto (do CSV à resposta)](#5-fluxo-do-projeto-do-csv-à-resposta)
6. [`regra_fixa.py` explicado](#6-regra_fixapy-explicado)
7. [`rede_neural.py` explicado](#7-rede_neuralpy-explicado)
8. [`train.py` explicado](#8-trainpy-explicado)
9. [`api.py` explicado](#9-apipy-explicado)
10. [Os 7 endpoints, um a um](#10-os-7-endpoints-um-a-um)
11. [Como rodar e usar](#11-como-rodar-e-usar)
12. [Resultados do treinamento](#12-resultados-do-treinamento)
13. [Perguntas frequentes](#13-perguntas-frequentes)

---

## 1. Visão geral e cenário

O PDF do projeto descreve um cenário de negócio: uma empresa quer **integrar IA no
sistema dela sem precisar de interface complexa nem banco de dados** — só uma **API**
que recebe dados e devolve **decisões inteligentes em tempo real**.

Neste projeto, o "negócio" é educação: dado o perfil de um aluno (quanto joga, quanto
estuda, presença, sono, estresse etc.), queremos **prever/classificar o desempenho dele**.

A API entrega 6 capacidades exigidas pelo PDF:

| Capacidade | Como o projeto entrega |
|---|---|
| Prever comportamento (classificação) | `RandomForestClassifier` → `/predict` |
| Comparar com regra fixa | heurística sem ML → `/predict-rule` |
| Segmentar dados (clustering) | `KMeans` → `/cluster` |
| Gerar previsões (forecast) | `RandomForestRegressor` → `/forecast` |
| Explicar decisões | `DecisionTreeClassifier` → `/explain` |
| Comparar clássico vs rede neural | RandomForest vs rede NumPy → `/compare-models` |

A arquitetura é simples e **sem banco de dados**:

```
Cliente (navegador / Postman / PowerShell)
        │  (requisição HTTP com JSON)
        ▼
API (FastAPI)  ──►  Modelos ML (arquivos .pkl)  ──►  treinados a partir do  CSV
```

---

## 2. O dataset

**Arquivo:** `Banco_de_dados.csv` — 8.000 alunos, uma linha por aluno.

> ⚠️ **Atenção a uma pegadinha do projeto:** existe um arquivo chamado
> `Gaming_Academic_Performance.csv` que, apesar do nome `.csv`, **não é uma planilha** —
> é um *script Python* (a rede neural original feita no Google Colab). Os dados de
> verdade estão em **`Banco_de_dados.csv`**. Por isso o `train.py` lê o `Banco_de_dados.csv`.

### Colunas

| Coluna | Tipo | Usada no modelo? | Significado |
|---|---|---|---|
| `student_id` | inteiro | ❌ | Identificador (ignorado) |
| `age` | inteiro | ❌ | Idade (não usada) |
| `gender` | texto | ✅ categórica | Male / Female / Other |
| `gaming_hours` | número | ✅ numérica | Horas de jogo por dia |
| `study_hours` | número | ✅ numérica | Horas de estudo por dia |
| `sleep_hours` | número | ✅ numérica | Horas de sono |
| `attendance` | número | ✅ numérica | % de presença nas aulas |
| `gaming_genre` | texto | ✅ categórica | Casual / FPS / RPG |
| `social_activity` | número | ✅ numérica | Nível de atividade social |
| `device_usage` | número | ❌ | Uso de dispositivo (não usada) |
| `reaction_time_ms` | número | ❌ | Tempo de reação (não usada) |
| `addiction_score` | número | ✅ numérica | Score de vício em jogos |
| `stress_level` | texto | ✅ categórica | Low / Medium / High |
| `grades` | número | ✅ **ALVO** | Nota final (0–100) |

São **9 features** usadas (6 numéricas + 3 categóricas) e **1 alvo** (`grades`).

### O alvo: nota vira "classe"

A nota `grades` é um número de 0 a 100. Para a **classificação**, transformamos em 3 faixas:

```python
def classificar_nota(nota):
    if nota < 50:   return 0   # Baixo  (0-49)
    elif nota < 75: return 1   # Médio  (50-74)
    else:           return 2   # Alto   (75-100)
```

Então o projeto trabalha o alvo de **duas formas**:
- como **classe** (0/1/2) → usado pela classificação, árvore e rede neural;
- como **número** (a nota original) → usado pela regressão (`/forecast`).

---

## 3. Estrutura de arquivos

```
A3 - IA/
├── Banco_de_dados.csv         # dados reais (8000 alunos)
├── Gaming_Academic_Performance.csv  # (na verdade é a rede neural original em Python)
├── requirements.txt           # dependências
│
├── train.py                   # TREINA todos os modelos e salva os .pkl
├── api.py                     # SERVE os modelos via FastAPI (os endpoints)
├── rede_neural.py             # rede neural NumPy encapsulada (classe reutilizável)
├── regra_fixa.py              # baseline heurístico (sem ML)
│
├── modelo_random_forest.pkl   # } 
├── modelo_decision_tree.pkl   # }
├── modelo_kmeans.pkl          # }  gerados pelo train.py
├── modelo_rede_neural.pkl     # }
├── modelo_regressao.pkl       # }
├── info_modelos.pkl           # } métricas + perfis (para /model-info)
│
└── DOCUMENTACAO.md            # este arquivo
```

**Quem depende de quem:**
- `train.py` importa `rede_neural.py` e `regra_fixa.py`, lê o CSV e **gera os `.pkl`**.
- `api.py` importa `rede_neural.py` e `regra_fixa.py`, **carrega os `.pkl`** e expõe os endpoints.
- Os `.pkl` são a "ponte": treinados uma vez, usados a cada requisição.

---

## 4. Conceitos de ML usados

Antes do código, os 6 "tipos de inteligência" do projeto em linguagem simples:

| Técnica | O que faz | Analogia |
|---|---|---|
| **Regra fixa** | Decisão por `if/else` definido à mão (sem aprender) | Receita de bolo fixa |
| **RandomForest (classificação)** | Centenas de árvores votam na classe | Assembleia que vota |
| **Árvore de decisão** | Uma única árvore de perguntas, legível | Fluxograma de perguntas |
| **KMeans (clustering)** | Agrupa alunos parecidos sem saber a nota | Separar peças por semelhança |
| **RandomForest (regressão)** | Prevê um **número** (a nota) em vez de classe | Estimar preço de um imóvel |
| **Rede neural (NumPy)** | Camadas de "neurônios" que aprendem padrões | Cérebro simplificado |

Dois conceitos transversais importantes:

- **Treino x Teste:** dividimos os 8000 alunos em 80% para *treinar* (o modelo aprende)
  e 20% para *testar* (medir se acertaria em dados que nunca viu). Isso evita "decoreba".
- **Pré-processamento:** modelos não entendem texto ("Male") nem gostam de escalas
  diferentes (horas de 0–10 vs presença de 0–100). Então **codificamos** texto em número
  e **normalizamos** os números para escalas comparáveis.

---

## 5. Fluxo do projeto (do CSV à resposta)

```
                    ┌─────────────────── train.py (roda 1x) ───────────────────┐
 Banco_de_dados.csv │  lê CSV → separa X (features) e y (alvo)                  │
        │           │  divide treino/teste (80/20)                             │
        └──────────►│  treina: RandomForest, Árvore, KMeans, Regressão, Rede   │
                    │  mede métricas + cria perfis de cluster                  │
                    │  salva tudo em arquivos .pkl                             │
                    └───────────────────────────┬──────────────────────────────┘
                                                 │ (.pkl no disco)
                    ┌────────────────────────────▼─── api.py (fica ligado) ────┐
   seus dados ─────►│  recebe JSON → valida com Pydantic → monta as features   │
   (JSON via HTTP)  │  chama o modelo certo → devolve a resposta em JSON        │
                    └──────────────────────────────────────────────────────────┘
```

A ideia central: **treinar é caro e feito uma vez; prever é barato e feito a cada chamada.**
Por isso separamos `train.py` (offline) de `api.py` (online).

---

## 6. `regra_fixa.py` explicado

É o módulo **mais simples** e serve de "controle": resolve o mesmo problema **sem ML**,
só com regras escritas à mão. Serve para responder *"o ML é mesmo melhor que um `if`?"*.

```python
def classificar_regra(gaming_hours, study_hours, attendance, addiction_score):
    if study_hours >= 6.5 and attendance >= 75:
        return 2, "study_hours >= 6.5 E attendance >= 75 -> Alto"
    if gaming_hours >= 6 and study_hours < 3 and addiction_score >= 10:
        return 0, "gaming_hours >= 6 E study_hours < 3 E addiction_score >= 10 -> Baixo"
    if study_hours < 2.5 and attendance < 70:
        return 0, "study_hours < 2.5 E attendance < 70 -> Baixo"
    return 1, "demais casos -> Medio"
```

- **Entrada:** 4 números do aluno.
- **Saída:** uma tupla `(classe, frase_explicando_a_regra)`. A frase deixa transparente
  *qual* regra disparou — útil no endpoint `/predict-rule`.
- **Lógica:** quem estuda muito e tem presença alta → Alto; quem joga demais, estuda pouco
  e tem vício alto → Baixo; etc. São limiares "no olho", não aprendidos.

```python
def classificar_df(df) -> np.ndarray:
    return np.array([
        classificar_regra(row.gaming_hours, row.study_hours,
                           row.attendance, row.addiction_score)[0]
        for row in df.itertuples()
    ])
```

- Aplica a regra a um **DataFrame inteiro** de uma vez (cada linha vira uma previsão).
- O `[0]` pega só a classe (descarta a frase).
- Usado no `train.py` para **medir a acurácia** da regra no conjunto de teste e comparar
  com o ML. (Resultado real: ~57% — bem acima do "chute" de 33%, mas bem abaixo dos ~84% do ML.)

---

## 7. `rede_neural.py` explicado

Aqui está a **rede neural feita "do zero" com NumPy** (sem TensorFlow/PyTorch),
reaproveitando o código original do Colab, mas organizada como uma **classe reutilizável
e salvável**.

### Por que uma classe?

O script original treinava com variáveis globais (`W1`, `b1`...) e não dava para *salvar*
nem *reusar* na API. Encapsulando em uma classe `RedeNeuralNumPy`, os pesos viram
**atributos do objeto**, e o objeto inteiro pode ser salvo em `.pkl` com joblib.

### Pré-processamento próprio

A rede usa **codificação e normalização diferentes** do scikit-learn:

```python
GENDER_MAP = {"Male": 0, "Female": 1, "Other": 2}
GENRE_MAP  = {"Casual": 0, "FPS": 1, "RPG": 2}
STRESS_MAP = {"Low": 0, "Medium": 1, "High": 2}
```

- **Label Encoding manual:** transforma cada texto em um número inteiro (0,1,2).
- A rede espera **exatamente 9 números numa ordem fixa**. Duas funções garantem isso:
  - `construir_matriz(df)` → monta uma matriz `(N, 9)` para um DataFrame (usado no treino).
  - `vetor_estudante(...)` → monta `(1, 9)` para um único aluno (usado na API).

### A arquitetura

```
Entrada (9 features) → Camada oculta (16 neurônios, ReLU) → Saída (3 classes, Softmax)
```

Os pesos da rede:
- `W1` (9×16) e `b1` — conectam a entrada à camada oculta;
- `W2` (16×3) e `b2` — conectam a camada oculta à saída;
- `X_min` e `X_max` — guardados para normalizar dados novos **na mesma escala do treino**.

### Funções de ativação

```python
def relu(z):    return np.maximum(0, z)        # zera valores negativos
def softmax(z): ...                            # transforma scores em probabilidades (somam 1)
```

- **ReLU:** dá "não-linearidade" — sem ela, a rede seria só uma conta linear.
- **Softmax:** na saída, converte 3 números quaisquer em 3 probabilidades que somam 100%.

### `forward()` — a previsão (o coração pedido no projeto)

```python
def forward(self, X_norm):
    _, _, _, A2 = self._forward_completo(X_norm)
    return A2
```

`forward` é o "passe para frente": pega a entrada normalizada e calcula as probabilidades:

```
Z1 = X · W1 + b1      →   A1 = ReLU(Z1)      (camada oculta)
Z2 = A1 · W2 + b2     →   A2 = Softmax(Z2)   (probabilidades finais)
```

- `forward(X_norm)` é a **API pública** (recebe já normalizado, devolve probabilidades).
- `predict_proba(X_raw)` é o atalho usado na API: recebe os 9 números **crus**, normaliza
  internamente com `X_min/X_max` e chama o `forward`.

### `fit()` — o treino

```python
def fit(self, X_raw, y_labels, epocas=300, learning_rate=0.05, batch_size=64):
```

Treinar = ajustar os pesos para errar menos. O laço repete 300 vezes (épocas):
1. Embaralha os dados e divide em **mini-lotes** de 64 alunos.
2. Para cada lote: faz o `forward` (prevê) e o `_backward` (corrige).
3. `_backward` usa **gradiente descendente** + **regra da cadeia** (cálculo) para empurrar
   cada peso na direção que reduz o erro.
4. A cada 50 épocas imprime a **loss** (erro médio) — ela deve cair com o tempo.

> Resumo: `fit` ensina a rede; `forward`/`predict_proba` usam o que ela aprendeu.

---

## 8. `train.py` explicado

É o **script de treinamento**. Roda uma vez (ou sempre que os dados mudarem) e produz
os arquivos `.pkl`. Vamos por blocos.

### 8.1 Configurações e carga de dados

```python
NUMERIC_FEATURES = ["gaming_hours","study_hours","sleep_hours",
                    "attendance","social_activity","addiction_score"]
CATEGORICAL_FEATURES = ["gender","gaming_genre","stress_level"]
TARGET = "grades"
```

```python
def carregar_dados(path):
    df = pd.read_csv(path)
    y     = df[TARGET].apply(classificar_nota)   # alvo como CLASSE (0/1/2)
    y_num = df[TARGET].clip(upper=100.0)         # alvo como NÚMERO (nota, p/ regressão)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return X, y, y_num
```

- `X` = as 9 features. `y` = classe. `y_num` = a nota (algumas passam de 100 no dataset,
  por isso o `clip(upper=100)`).

### 8.2 O pré-processador (compartilhado pelos modelos sklearn)

```python
def construir_preprocessador():
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),       # normaliza números
        ("cat", OneHotEncoder(handle_unknown="ignore"),    # vira colunas 0/1
                CATEGORICAL_FEATURES),
    ])
```

- **StandardScaler:** coloca cada número numa escala com média 0 e desvio 1 (assim
  "horas de jogo" e "presença" pesam de forma justa).
- **OneHotEncoder:** transforma `gender=Male/Female/Other` em 3 colunas 0/1
  (modelos não entendem texto).
- Tudo vira um **Pipeline**: `[pré-processador → modelo]`. A vantagem: o modelo salvo já
  inclui o pré-processamento, então a API manda os **dados crus** e o pipeline cuida do resto.

### 8.3 Classificadores (módulos 2 e 3 do PDF)

`treinar_classificadores(...)`:
- Treina o **RandomForestClassifier** (200 árvores) → o `/predict`.
- Treina o **DecisionTreeClassifier** (profundidade 5, para ficar legível) → o `/explain`.
- Para cada um, calcula a **acurácia** e imprime o `classification_report`
  (precision/recall/f1 por classe).
- `export_text(...)` imprime a árvore em texto (as "regras" aprendidas).
- Retorna os 2 pipelines **e** os dicionários de métricas (para o `/model-info`).

### 8.4 KMeans + perfis (módulo 4)

`treinar_kmeans(...)`:
- Treina o **KMeans** com 3 clusters (agrupa alunos parecidos, **sem olhar a nota**).
- Depois, para dar **significado** aos clusters, calcula a **nota média de cada grupo** e
  ordena: o grupo de menor média vira *"Risco / baixo desempenho"*, o do meio
  *"Equilibrado / médio"*, o de maior média *"Dedicado / alto desempenho"*.
- Esse mapa `cluster → perfil` é salvo para o endpoint `/cluster` devolver um rótulo
  legível em vez de só um número.

### 8.5 Regressão / forecast (módulo 5)

`treinar_regressao(...)`:
- Treina um **RandomForestRegressor** para prever a **nota numérica** (não a classe).
- Mede 3 métricas de regressão:
  - **R²** (0 a 1, quanto maior melhor — explica quanto da variação o modelo capta);
  - **MAE** (erro médio absoluto, em pontos da nota);
  - **RMSE** (parecido com MAE, mas pune mais os erros grandes).
- É o que alimenta o `/forecast`.

### 8.6 Rede neural (módulo 6)

`treinar_rede_neural(...)`:
- Instancia `RedeNeuralNumPy()` e chama `.fit(...)` com as features no formato da rede.
- Mede a acurácia no teste para comparar com o RandomForest.

### 8.7 Regra fixa (módulo 1)

`avaliar_regra_fixa(...)`:
- Aplica a heurística no conjunto de teste e mede a acurácia — assim o `/model-info`
  consegue mostrar "regra fixa: 57%" vs "ML: 84%".

### 8.8 Métricas e persistência

```python
def montar_info(...):   # junta tudo num dicionário (tipos, métricas, features, perfis)
def salvar_modelos(...): # joblib.dump de cada modelo + info_modelos.pkl
```

- `montar_info` monta o JSON que o `/model-info` devolve.
- `salvar_modelos` grava 6 arquivos: 5 modelos + `info_modelos.pkl`.

### 8.9 `main()` — a orquestração

```python
X, y, y_num = carregar_dados(DATA_PATH)
X_train, X_test, y_train, y_test, ynum_train, ynum_test = train_test_split(
    X, y, y_num, test_size=0.2, random_state=42, stratify=y)
```

- **`train_test_split`** separa 80% treino / 20% teste.
- **`stratify=y`** garante que as 3 classes apareçam na mesma proporção nos dois lados.
- **`random_state=42`** fixa o sorteio: rodar de novo dá o mesmo resultado (reprodutível).
- Depois chama cada função de treino, monta o `info` e salva tudo.

---

## 9. `api.py` explicado

É o **servidor** (FastAPI). Fica ligado esperando requisições.

### 9.1 Carregamento dos modelos (uma vez, no boot)

```python
modelo_rf  = joblib.load("modelo_random_forest.pkl")
modelo_dt  = joblib.load("modelo_decision_tree.pkl")
modelo_km  = joblib.load("modelo_kmeans.pkl")
modelo_nn  = joblib.load("modelo_rede_neural.pkl")
modelo_reg = joblib.load("modelo_regressao.pkl")
info_modelos = joblib.load("info_modelos.pkl")
```

- Carregados **uma vez quando a API sobe** (não a cada requisição → rápido).
- Se os `.pkl` não existem, a API avisa: *"Rode `python train.py` primeiro"*.
- O `import` de `RedeNeuralNumPy` é necessário para o joblib **reconstruir** o objeto da rede.

### 9.2 Validação de entrada com Pydantic

```python
class Estudante(BaseModel):
    gaming_hours: float = Field(..., ge=0, le=24, ...)
    ...
    gender: Literal["Male","Female","Other"] = Field(...)
```

A classe `Estudante` é o **contrato de entrada**. O Pydantic **valida automaticamente**:
- tipos (tem que ser número);
- limites (`ge=0, le=24` → horas entre 0 e 24; presença até 100);
- valores permitidos (`Literal[...]` → `gender` só aceita os 3 textos válidos).

Se o cliente mandar algo inválido (ex.: `gender="X"` ou `attendance=200`), a API responde
**erro 422 explicando o problema** — antes mesmo de chamar o modelo.

```python
def to_dataframe(self):
    dados = {col: [getattr(self, col)] for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    return pd.DataFrame(dados)
```

- Converte o aluno recebido num **DataFrame de 1 linha** na ordem certa, do jeito que os
  pipelines do scikit-learn esperam.

### 9.3 Schemas de saída

`PredictResponse`, `RuleResponse`, `ForecastResponse`, etc. definem o **formato da resposta**.
Isso documenta a API e garante respostas consistentes. Ex.: `CompareResponse` inclui
`mais_preciso` e `mais_rapido` para responder exatamente o que o módulo 6 pede.

### 9.4 Os endpoints

Cada função decorada com `@app.post(...)` ou `@app.get(...)` é um endpoint. Detalhe deles
na próxima seção.

---

## 10. Os 7 endpoints, um a um

Todos (menos `/model-info`) recebem o mesmo JSON de aluno:

```json
{
  "gaming_hours": 2.0, "study_hours": 8.0, "sleep_hours": 7.5,
  "attendance": 92.0, "social_activity": 3.0, "addiction_score": 4.0,
  "gender": "Female", "gaming_genre": "Casual", "stress_level": "Low"
}
```

### `POST /predict` — classificação (RandomForest)
Pega o DataFrame, chama `modelo_rf.predict_proba` (probabilidade de cada classe), escolhe
a maior e devolve classe + probabilidades.
```json
{ "classe_prevista": "Alto (75-100)",
  "probabilidades": {"Baixo (0-49)":0.01,"Medio (50-74)":0.08,"Alto (75-100)":0.91} }
```

### `POST /predict-rule` — regra fixa (sem ML)
Chama `classificar_regra(...)` e devolve a classe + **qual regra disparou**. Permite
comparar lado a lado com `/predict`.
```json
{ "classe_prevista": "Alto (75-100)",
  "regra_aplicada": "study_hours >= 6.5 E attendance >= 75 -> Alto",
  "metodo": "regra fixa (sem ML)" }
```

### `POST /cluster` — segmentação (KMeans)
`modelo_km.predict` diz a qual grupo o aluno pertence; o mapa de perfis traduz o número
num rótulo.
```json
{ "cluster": 1, "perfil": "Dedicado / alto desempenho" }
```

### `POST /forecast` — previsão da nota (regressão)
`modelo_reg.predict` devolve a **nota numérica estimada** (limitada a 0–100), mais a faixa.
```json
{ "nota_prevista": 98.81, "classe_estimada": "Alto (75-100)" }
```

### `POST /explain` — explicação (árvore de decisão)
A função `_extrair_caminho_decisao` **percorre a árvore** seguindo as respostas do aluno e
lista as condições (regras) que levaram à classe — o "porquê" da decisão.
```json
{ "classe_prevista": "Baixo (0-49)",
  "regras": ["num__study_hours <= 0.28 (valor=-1.54)",
             "num__gaming_hours > 0.40 (valor=1.70)", ...] }
```
> Os nomes têm prefixo (`num__`) e os valores estão **normalizados** (escala do StandardScaler),
> porque a árvore "pensa" nos dados já transformados. É normal.

### `POST /compare-models` — clássico vs rede neural
Roda RandomForest **e** rede neural no mesmo aluno, mede o **tempo** de cada um
(`time.perf_counter`) e usa as **acurácias** salvas no treino para dizer quem é mais preciso
e quem é mais rápido.
```json
{ "rede_neural_numpy": {"classe_prevista":"...","acuracia_teste":0.8594,"tempo_ms":0.08},
  "random_forest":     {"classe_prevista":"...","acuracia_teste":0.8413,"tempo_ms":28.7},
  "concordam": true, "mais_preciso": "Rede Neural (NumPy)", "mais_rapido": "Rede Neural (NumPy)" }
```

### `GET /model-info` — metadados (sem corpo)
Devolve o `info_modelos.pkl`: tipo de cada modelo, métricas do treino, features usadas e
perfis dos clusters. É o "raio-x" do projeto.

---

## 11. Como rodar e usar

### Pré-requisitos (uma vez)
```powershell
python -m pip install -r requirements.txt
```

### Passo 1 — Treinar (gera os .pkl)
```powershell
python train.py
```
Só precisa repetir se mudar os dados ou os modelos.

### Passo 2 — Subir a API (deixe o terminal aberto)
```powershell
python -m uvicorn api:app --reload
```
> Use `python -m uvicorn` (e não só `uvicorn`), porque o executável não está no PATH.

### Passo 3 — Usar (3 opções)

**a) Navegador (mais fácil):** abra `http://127.0.0.1:8000/docs`, clique no endpoint →
*Try it out* → edite o JSON → *Execute* → veja a resposta.

**b) PowerShell:**
```powershell
$aluno = @{ gaming_hours=2.0; study_hours=8.0; sleep_hours=7.5; attendance=92.0;
  social_activity=3.0; addiction_score=4.0; gender="Female"; gaming_genre="Casual";
  stress_level="Low" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $aluno -ContentType "application/json"
```

**c) Postman:** método POST, URL do endpoint, body → raw → JSON.

---

## 12. Resultados do treinamento

Valores obtidos no conjunto de teste (1600 alunos que o modelo nunca viu):

| Modelo | Métrica | Resultado |
|---|---|---|
| Rede Neural (NumPy) | acurácia | **85.9%** 🥇 |
| RandomForest (classificação) | acurácia | 84.1% |
| Árvore de decisão | acurácia | 77.4% |
| Regra fixa (sem ML) | acurácia | 56.9% |
| RandomForest (regressão) | R² / MAE / RMSE | 0.93 / 4.74 / 6.07 |

**Leituras importantes:**
- O ML (84–86%) é **bem melhor** que a regra fixa (57%) → justifica usar IA.
- A rede neural ficou **mais precisa e mais rápida** que o RandomForest no `/compare-models`.
- A regressão tem **R²=0.93** (excelente) e erra a nota em **~4.7 pontos** em média.
- Clusters: ~2557 alunos em "Risco", ~1842 "Equilibrado", ~2001 "Dedicado".

---

## 13. Perguntas frequentes

**P: Preciso treinar toda vez que uso a API?**
Não. Treina-se uma vez (`train.py`), os `.pkl` ficam salvos e a API só os carrega.

**P: Por que a árvore (`/explain`) mostra valores estranhos tipo -1.54?**
Porque ela trabalha sobre os dados **normalizados** (StandardScaler). -1.54 significa
"bem abaixo da média". É o custo de ter explicação fiel ao que o modelo realmente vê.

**P: Por que a rede neural usa um pré-processamento diferente do RandomForest?**
Para ser fiel ao código original do Colab (Label Encoding + Min-Max). Cada modelo carrega
o próprio pré-processamento, então não há conflito — a API manda os dados crus para os dois.

**P: O `/forecast` e o `/predict` podem discordar?**
Raramente, mas pode. São modelos diferentes (regressão vs classificação). Em geral
concordam: nota alta prevista ↔ classe "Alto".

**P: Como mudo o dataset?**
Troque o `Banco_de_dados.csv` (mantendo as mesmas colunas) e rode `python train.py` de novo.

**P: A regra fixa "aprende"?**
Não. É `if/else` fixo. Ela existe de propósito como baseline — para provar que vale a pena
usar modelos que aprendem.
```
