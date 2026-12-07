"""Carga y limpieza del dataset (la misma lógica que la Fase 0 del notebook)."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RAIZ = Path(__file__).resolve().parents[1]
RUTA_RAW = RAIZ / "data" / "raw" / "cardio_train.csv"

# Rangos plausibles (Fase 0, paso 3)
RANGOS = {
    "ap_hi": (70, 250),
    "ap_lo": (40, 150),
    "height": (120, 220),
    "weight": (30, 200),
}

# Variables que usan los modelos predictivos (Fase 3)
VARS_MODELO = ["age_years", "bmi", "ap_hi", "ap_lo", "smoke", "alco", "active",
               "male", "chol_2", "gluc_2", "chol_3", "gluc_3"]
VARS_PCA = ["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo"]
CONFUSORES = ["age_years", "male", "smoke", "alco"]
MEDIADORES = ["bmi", "cholesterol", "gluc", "ap_hi"]


def cargar_raw(ruta=RUTA_RAW) -> pd.DataFrame:
    """Lee el CSV original de Kaggle (separado por ';')."""
    return pd.read_csv(ruta, sep=";")


def filas_imposibles(df: pd.DataFrame) -> pd.Series:
    """True en las filas con algún valor fisiológicamente imposible."""
    malo = pd.Series(False, index=df.index)
    for col, (lo, hi) in RANGOS.items():
        malo |= ~df[col].between(lo, hi)
    malo |= df["ap_lo"] >= df["ap_hi"]
    return malo


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Saca id y duplicados, pasa la edad a años, elimina imposibles y agrega el IMC."""
    out = df.drop(columns="id", errors="ignore").drop_duplicates()
    if "age" in out:
        out["age_years"] = out["age"] / 365.25
        out = out.drop(columns="age")
    out = out[~filas_imposibles(out)].reset_index(drop=True)
    out["bmi"] = imc(out["weight"], out["height"])
    return out


def imc(peso_kg, altura_cm):
    """Índice de masa corporal = peso / altura(m)^2."""
    return peso_kg / (np.asarray(altura_cm) / 100) ** 2


def armar_X(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz de variables para los modelos (dummies de sexo, colesterol y glucosa)."""
    X = df[["age_years", "bmi", "ap_hi", "ap_lo", "smoke", "alco", "active"]].copy()
    X["male"] = (df["gender"] == 2).astype(int)
    for k in [2, 3]:
        X[f"chol_{k}"] = (df["cholesterol"] == k).astype(int)
        X[f"gluc_{k}"] = (df["gluc"] == k).astype(int)
    return X[VARS_MODELO]


def paciente_a_df(edad, sexo_hombre, altura, peso, ap_hi, ap_lo, colesterol, glucosa,
                  fuma, alcohol, activo) -> pd.DataFrame:
    """Convierte los datos de un paciente (formulario de la app) en una fila para armar_X."""
    return pd.DataFrame([{
        "age_years": float(edad), "gender": 2 if sexo_hombre else 1,
        "height": float(altura), "weight": float(peso), "bmi": float(imc(peso, altura)),
        "ap_hi": float(ap_hi), "ap_lo": float(ap_lo),
        "cholesterol": int(colesterol), "gluc": int(glucosa),
        "smoke": int(fuma), "alco": int(alcohol), "active": int(activo),
    }])
