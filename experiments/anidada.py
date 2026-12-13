import json, os, warnings
warnings.filterwarnings("ignore")
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.neural_network import MLPClassifier
X, y = make_classification(n_samples=1000, n_features=140, n_informative=30,
                           n_redundant=0, n_classes=4, random_state=42)
grid = {"hidden_layer_sizes": [(32,), (64, 32), (128, 64)], "alpha": [1e-4, 1e-2, 1.0, 3.0]}
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
gs = GridSearchCV(MLPClassifier(max_iter=300, random_state=42), grid, cv=inner, scoring="accuracy", n_jobs=-1)
cv = cross_validate(gs, X, y, cv=outer, scoring=["accuracy", "f1_macro"], return_estimator=True)
r = dict(acc=float(cv["test_accuracy"].mean()), std=float(cv["test_accuracy"].std()), f1=float(cv["test_f1_macro"].mean()),
         chosen=[str(e.best_params_) for e in cv["estimator"]])
print(r); json.dump(r, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "anidada.json"), "w"), indent=1)
