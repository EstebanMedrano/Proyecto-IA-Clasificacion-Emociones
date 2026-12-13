"""Mide el tiempo de entrenamiento y de prediccion por fotograma del algoritmo base (CPU)."""
import time, platform, os, warnings
import numpy as np
from sklearn.datasets import make_classification
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")

X, y = make_classification(n_samples=1000, n_features=140, n_informative=30,
                           n_redundant=0, n_classes=4, random_state=42)
m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
t = time.perf_counter(); m.fit(X[:800], y[:800]); t_fit = time.perf_counter() - t
x = X[800:801]; tiempos = []
for _ in range(2000):
    t = time.perf_counter(); m.predict_proba(x); tiempos.append(time.perf_counter() - t)
print(f"CPU: {platform.processor()} ({os.cpu_count()} nucleos)")
print(f"Entrenamiento (800 muestras): {t_fit:.2f} s")
print(f"Prediccion por fotograma (mediana de 2000): {np.median(tiempos) * 1e3:.3f} ms")
