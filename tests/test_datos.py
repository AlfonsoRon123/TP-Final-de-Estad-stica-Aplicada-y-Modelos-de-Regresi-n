"""Pruebas de la limpieza y de la matriz de variables (src/datos.py)."""
import numpy as np
import pandas as pd

from src.datos import VARS_MODELO, armar_X, filas_imposibles, imc, limpiar, paciente_a_df


def crudo():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "age": [18393, 20228, 18857, 18393, 21000],
        "gender": [2, 1, 1, 2, 1], "height": [168, 156, 165, 168, 100],
        "weight": [62.0, 85.0, 64.0, 62.0, 70.0],
        "ap_hi": [110, 140, 130, 110, 120], "ap_lo": [80, 90, 140, 80, 80],
        "cholesterol": [1, 3, 3, 1, 1], "gluc": [1, 1, 1, 1, 2],
        "smoke": [0, 0, 0, 0, 1], "alco": [0, 0, 0, 0, 0], "active": [1, 1, 0, 1, 0], "cardio": [0, 1, 1, 0, 0],
    })


def test_limpiar_saca_duplicados_e_imposibles():
    df = limpiar(crudo())
    # fila 4 = duplicado de la 1 (sin id); fila 3 tiene diastólica >= sistólica; fila 5 mide 100 cm
    assert len(df) == 2
    assert not filas_imposibles(df).any()
    assert "id" not in df and "age" not in df
    assert df["age_years"].between(30, 70).all()


def test_imc():
    assert np.isclose(imc(80, 200), 20.0)


def test_armar_X_columnas_y_dummies():
    X = armar_X(limpiar(crudo()))
    assert list(X.columns) == VARS_MODELO
    assert X.isna().sum().sum() == 0
    assert X.loc[0, "male"] == 1 and X.loc[1, "chol_3"] == 1 and X.loc[1, "chol_2"] == 0


def test_paciente_a_df_es_compatible_con_armar_X():
    pac = paciente_a_df(55, True, 170, 80, 140, 90, 2, 1, False, True, True)
    X = armar_X(pac)
    assert X.shape == (1, len(VARS_MODELO))
    assert X.loc[0, "chol_2"] == 1 and X.loc[0, "alco"] == 1 and X.loc[0, "male"] == 1
