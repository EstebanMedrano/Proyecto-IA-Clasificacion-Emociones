import json, os, warnings
warnings.filterwarnings("ignore")
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
X, y = make_classification(n_samples=1000, n_features=140, n_informative=30,
                           n_redundant=0, n_classes=4, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
configs = []
for hl in [(32,), (64, 32), (128, 64)]:
    for alpha in [1e-4, 1e-2, 1.0, 3.0]:
        configs.append(dict(hidden_layer_sizes=hl, alpha=alpha, early_stopping=False))
for alpha in [1e-4, 1.0]:
    configs.append(dict(hidden_layer_sizes=(64, 32), alpha=alpha, early_stopping=True))
out = []
for c in configs:
    m = MLPClassifier(activation="relu", solver="adam", max_iter=300, random_state=42, **c)
    cv = cross_validate(m, X, y, cv=skf, scoring=["accuracy", "f1_macro"], return_train_score=True)
    r = dict(hl=str(c["hidden_layer_sizes"]), alpha=c["alpha"], es=c["early_stopping"],
             acc=float(cv["test_accuracy"].mean()), std=float(cv["test_accuracy"].std()),
             f1=float(cv["test_f1_macro"].mean()), train=float(cv["train_accuracy"].mean()))
    out.append(r); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "regularizacion.json"), "w"), indent=1)
