# Clasificación de estados emocionales en adolescentes mediante visión artificial multimodal

**Materia:** Inteligencia Artificial (SIS-252) · Universidad Católica Boliviana "San Pablo", Cochabamba
**Autor:** Victor Esteban Medrano Zeballos · victor.medrano.z@ucb.edu.bo
**Docente:** MSc. Ing. Oscar Contreras Carrasco

## Descripción

Sistema de visión artificial pensado como **herramienta de alerta temprana** (no como diagnóstico clínico) para apoyar la salud mental de adolescentes. Usa dos fuentes visuales: la **malla facial** y la **postura esquelética** del tren superior. Cada fotograma se reduce con MediaPipe a un vector de **140 coordenadas** normalizadas: 57 puntos faciales y 13 corporales, cada uno con (x, y).

El artículo científico en formato IEEE está en [`articulo/articulo.pdf`](articulo/articulo.pdf).

## Estructura del repositorio

```
src/
  baseline_model.py        Algoritmo base: perceptrón multicapa (64-32, ReLU, Softmax, Adam)
  feature_extraction.py    Esqueleto de la extracción con MediaPipe (pendiente de integrar)
  model_cnn_rnn.py         Esqueleto del modelo híbrido CNN-1D + LSTM (pendiente)
experiments/
  experimentos.py          Línea de azar, regresión Softmax y MLP; partición 80/20 y VC de 5 particiones;
                           matriz de confusión; cuantización int8
  regularizacion.py        Sensibilidad del MLP al tamaño de las capas, a la regularización L2 y a la parada temprana
  anidada.py               Validación cruzada anidada (búsqueda en malla interna)
  costo_computacional.py   Tiempo de entrenamiento y de predicción por fotograma en CPU
results/                   Resultados (.json) y figuras generadas por los experimentos
articulo/                  Artículo en LaTeX (IEEEtran), PDF compilado y figuras
curva_aprendizaje.png      Curva de pérdida del avance anterior
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python src/baseline_model.py            # algoritmo base original (60,0 % en la partición 80/20)
python experiments/experimentos.py      # comparación de modelos y cuantización -> results/
python experiments/regularizacion.py    # análisis de sensibilidad -> results/regularizacion.json
python experiments/anidada.py           # validación cruzada anidada -> results/anidada.json
python experiments/costo_computacional.py
```

Todas las semillas están fijadas en 42, así que los resultados se pueden reproducir.

## Resultados (validación del flujo con datos simulados)

| Modelo | Partición 80/20 | VC 5 particiones | Exactitud de entrenamiento |
|---|---|---|---|
| Azar estratificado | 27,5 % | 26,3 ± 3,2 % | 25,8 % |
| Regresión Softmax | 44,0 % | 50,5 ± 1,8 % | 77,2 % |
| MLP base (64-32) | 60,0 % | 62,5 ± 1,6 % | 100 % |
| MLP base cuantizado int8 | 60,0 % | — | — |
| MLP con L2 ajustada (VC anidada) | — | **75,9 ± 0,7 %** | — |

- La cuantización a 8 bits reduce los pesos de 43,9 KB a 11,3 KB y da las mismas predicciones (100 % de coincidencia).
- La predicción tarda menos de 0,1 ms por fotograma en una CPU de dos núcleos, sin GPU.

> **Importante:** estos experimentos usan datos simulados (`make_classification`) que tienen la misma forma que la salida del extractor (140 variables, 4 clases). Sirven para verificar que el flujo de entrenamiento, la evaluación y la cuantización funcionan. **No miden el reconocimiento de emociones reales.**

## Siguiente etapa

1. Integrar la extracción real con MediaPipe (Face Mesh + BlazePose) sobre RAVDESS, con 16 fotogramas por clip.
2. Evaluar dejando fuera a un actor distinto en cada iteración (*leave-one-subject-out*, 24 iteraciones), con ablación rostro / cuerpo / fusión.
3. Entrenar el modelo híbrido CNN-1D + LSTM y compararlo con el algoritmo base.
4. Desarrollar el prototipo con cámara web que envíe alertas al profesional de psicología.

## Datos

RAVDESS: S. R. Livingstone y F. A. Russo, *PLoS ONE* 13(5): e0196391, 2018. https://doi.org/10.5281/zenodo.1188976
El repositorio no incluye los videos, por su tamaño y su licencia.
