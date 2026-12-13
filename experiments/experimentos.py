"""
Experimentos de validacion del pipeline (datos simulados).
Reproduce el baseline de src/baseline_model.py y agrega:
  - linea base de azar y regresion Softmax
  - validacion cruzada estratificada de 5 particiones
  - diagnostico de sobreajuste (exactitud de entrenamiento vs prueba)
  - matriz de confusion
  - cuantizacion post-entrenamiento a 8 bits de los pesos del MLP
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + os.sep
os.makedirs(OUT, exist_ok=True)
res = {}

# 1. Mismos datos simulados que el repositorio (semilla 42)
X, y = make_classification(n_samples=1000, n_features=140, n_informative=30,
                           n_redundant=0, n_classes=4, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

def mlp():
    return MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                         solver="adam", max_iter=300, random_state=42)

modelos = {
    "azar_estratificado": DummyClassifier(strategy="stratified", random_state=42),
    "softmax": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "mlp_baseline": mlp(),
}

# 2. Particion fija 80/20 (protocolo del repositorio)
for nombre, m in modelos.items():
    m.fit(X_tr, y_tr)
    p = m.predict(X_te)
    res[nombre] = {
        "holdout_acc": accuracy_score(y_te, p),
        "holdout_f1_macro": f1_score(y_te, p, average="macro"),
        "train_acc": accuracy_score(y_tr, m.predict(X_tr)),
    }

base = modelos["mlp_baseline"]
p = base.predict(X_te)
print(classification_report(y_te, p, digits=2))
cm = confusion_matrix(y_te, p)
res["mlp_baseline"]["confusion"] = cm.tolist()
res["mlp_baseline"]["n_iter"] = int(base.n_iter_)
res["mlp_baseline"]["final_loss"] = float(base.loss_curve_[-1])
res["mlp_baseline"]["n_params"] = int(sum(w.size for w in base.coefs_) + sum(b.size for b in base.intercepts_))

# 3. Validacion cruzada estratificada k=5
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for nombre, m in [("azar_estratificado", DummyClassifier(strategy="stratified", random_state=42)),
                  ("softmax", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                  ("mlp_baseline", mlp())]:
    cv = cross_validate(m, X, y, cv=skf, scoring=["accuracy", "f1_macro"], return_train_score=True)
    res[nombre]["cv_acc_mean"] = float(cv["test_accuracy"].mean())
    res[nombre]["cv_acc_std"] = float(cv["test_accuracy"].std())
    res[nombre]["cv_f1_mean"] = float(cv["test_f1_macro"].mean())
    res[nombre]["cv_f1_std"] = float(cv["test_f1_macro"].std())
    res[nombre]["cv_train_acc_mean"] = float(cv["train_accuracy"].mean())

# 4. Cuantizacion post-entrenamiento a int8 (simetrica, por capa) del MLP baseline
def cuantizar(W):
    escala = np.abs(W).max() / 127.0
    return np.round(W / escala).clip(-127, 127).astype(np.int8), escala

q = mlp(); q.fit(X_tr, y_tr)
for i, W in enumerate(q.coefs_):
    Wq, s = cuantizar(W)
    q.coefs_[i] = Wq.astype(np.float64) * s
pq = q.predict(X_te)
res["mlp_int8"] = {
    "holdout_acc": accuracy_score(y_te, pq),
    "holdout_f1_macro": f1_score(y_te, pq, average="macro"),
    "agreement_with_fp": float((pq == p).mean()),
    "size_fp32_kb": res["mlp_baseline"]["n_params"] * 4 / 1024,
    "size_int8_kb": (sum(w.size for w in base.coefs_) + 4 * sum(b.size for b in base.intercepts_)) / 1024,
}

json.dump(res, open(OUT + "resultados.json", "w"), indent=2)
print(json.dumps(res, indent=2))

# 5. Figuras
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(base.loss_curve_, color="#1f3b73", lw=1.2)
ax.set_xlabel("Época")
ax.set_ylabel("Pérdida (entropía cruzada)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT + "curva_perdida.pdf")
fig.savefig(OUT + "curva_perdida.png", dpi=200)

fig, ax = plt.subplots(figsize=(2.6, 2.3))
ax.imshow(cm, cmap="Blues")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
fig.tight_layout()
fig.savefig(OUT + "matriz_confusion.pdf")
fig.savefig(OUT + "matriz_confusion.png", dpi=200)
