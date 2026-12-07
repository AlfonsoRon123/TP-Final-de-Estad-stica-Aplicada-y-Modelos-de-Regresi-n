"""Explicaciones para UN paciente (módulos 1 y 2 de la web app).

- `explicar_paciente`: cuánto mueve cada variable la probabilidad de ESE paciente (explicación local).
- `rango_arboles`: cuánto difieren entre sí los árboles del Random Forest para ese paciente.
- `proyectar_pca`: ubica al paciente en el plano PC1-PC2 (escalador y PCA ajustados solo con Train).
"""
import numpy as np
import pandas as pd

from src.datos import VARS_PCA, armar_X

# Variables "de formulario": cada una se reemplaza entera (sexo, colesterol y glucosa son 1 columna acá
# aunque en el modelo sean dummies), así la explicación habla el idioma del usuario.
VARS_EXPLICAR = ["age_years", "gender", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]


def explicar_paciente(modelo, pac: pd.DataFrame, referencia: dict) -> pd.Series:
    """Explicación local por reemplazo ("¿qué pasa si esta variable fuera la típica?").

    Para cada variable se reemplaza el valor del paciente por el valor de referencia (mediana o moda de Train)
    y se recalcula la probabilidad. Contribución = p(paciente) - p(paciente con esa variable típica).
    Positivo = esa variable le SUBE el riesgo respecto de un paciente típico. Describe al modelo, no causas.
    """
    p = modelo.predict_proba(armar_X(pac))[0, 1]
    filas = []
    for v in VARS_EXPLICAR:
        alt = pac.copy()
        alt[v] = referencia[v]
        filas.append(alt)
    p_alt = modelo.predict_proba(armar_X(pd.concat(filas, ignore_index=True)))[:, 1]
    return pd.Series(p - p_alt, index=VARS_EXPLICAR)


def rango_arboles(rf, pac: pd.DataFrame, q=(10, 90)):
    """Percentiles de la probabilidad que da cada árbol del bosque: si es ancho, el caso es dudoso."""
    X = armar_X(pac).to_numpy(dtype=float)
    votos = np.array([arbol.predict_proba(X)[0, 1] for arbol in rf.estimators_])
    return tuple(float(x) for x in np.percentile(votos, q))


def proyectar_pca(escalador, pca, pac: pd.DataFrame):
    """Coordenadas (PC1, PC2) del paciente. Solo usa `transform`: no se reajusta nada (sin fuga de datos)."""
    z = pca.transform(escalador.transform(pac[VARS_PCA]))
    return float(z[0, 0]), float(z[0, 1])
