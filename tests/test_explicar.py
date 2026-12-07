"""Pruebas de las explicaciones de un paciente (src/explicar.py) y de la falta de fuga de datos."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.datos import VARS_MODELO, VARS_PCA, armar_X, paciente_a_df
from src.explicar import VARS_EXPLICAR, explicar_paciente, proyectar_pca, rango_arboles

ART = Path(__file__).resolve().parents[1] / "app" / "artefactos"
N_TRAIN, N_TOTAL = 54_868, 68_586  # 80% de los 68.586 pacientes limpios


@pytest.fixture(scope="module")
def modelos():
    return joblib.load(ART / "modelos.joblib")


@pytest.fixture(scope="module")
def pred():
    return json.loads((ART / "resultados.json").read_text(encoding="utf-8"))["predictivo"]


def paciente_tipico(ref):
    return paciente_a_df(ref["age_years"], ref["gender"] == 2, 165, 165 ** 2 / 1e4 * ref["bmi"], ref["ap_hi"],
                         ref["ap_lo"], ref["cholesterol"], ref["gluc"], ref["smoke"], ref["alco"], ref["active"])


def test_paciente_tipico_no_tiene_contribuciones(modelos, pred):
    contrib = explicar_paciente(modelos["rf"], paciente_tipico(pred["referencia"]), pred["referencia"])
    assert list(contrib.index) == VARS_EXPLICAR
    assert np.allclose(contrib.values, 0, atol=1e-9)


def test_presion_alta_sube_el_riesgo(modelos, pred):
    pac = paciente_a_df(55, False, 165, 70, 170, 100, 1, 1, False, False, True)
    for nombre in ["rf", "logistica"]:
        contrib = explicar_paciente(modelos[nombre], pac, pred["referencia"])
        assert contrib["ap_hi"] > 0.05  # 170 de sistólica le suma más de 5 puntos vs 120


def test_rango_arboles_contiene_la_prediccion(modelos):
    pac = paciente_a_df(60, True, 170, 95, 160, 100, 3, 1, True, False, False)
    lo, hi = rango_arboles(modelos["rf"], pac)
    p = modelos["rf"].predict_proba(armar_X(pac))[0, 1]
    assert 0 <= lo <= p <= hi <= 1


def test_sin_fuga_escalador_y_pca_ajustados_solo_con_train(modelos):
    # Si se hubieran ajustado con todo el dataset, habrían visto 68.586 pacientes y no 54.868
    assert modelos["escalador_pca"].n_samples_seen_ == N_TRAIN
    assert modelos["pca"].n_samples_ == N_TRAIN
    assert modelos["rf"].n_features_in_ == len(VARS_MODELO)


def test_proyectar_pca_no_reajusta_nada():
    rng = np.random.default_rng(0)
    datos = rng.normal(size=(200, len(VARS_PCA))) * 10 + 100
    df = pd.DataFrame(datos, columns=VARS_PCA)
    esc = StandardScaler().fit(df)
    pca = PCA().fit(esc.transform(df))
    media, comp = esc.mean_.copy(), pca.components_.copy()
    pac = paciente_a_df(55, True, 170, 80, 140, 90, 1, 1, False, False, True)
    x, y = proyectar_pca(esc, pca, pac)
    assert np.isfinite([x, y]).all()
    assert np.array_equal(esc.mean_, media) and np.array_equal(pca.components_, comp)


def test_probabilidades_calibradas(pred):
    # Quality Gate: en Test, probabilidad predicha vs frecuencia real por tramo (deciles).
    # El Random Forest (el que recomienda la app) tiene que quedar a menos de 5 puntos; la logística, a menos de 8.
    for nombre, tolerancia in [("Random Forest", 0.05), ("Logística", 0.08)]:
        c = pred["calibracion"][nombre]
        assert np.max(np.abs(np.array(c["pred"]) - np.array(c["real"]))) < tolerancia
