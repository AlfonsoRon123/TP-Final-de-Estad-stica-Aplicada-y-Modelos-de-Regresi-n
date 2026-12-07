"""Pruebas de humo de la web app: los artefactos existen, son coherentes y cada página corre sin errores."""
import json
from pathlib import Path

import joblib
import pytest

from src.datos import armar_X, paciente_a_df

RAIZ = Path(__file__).resolve().parents[1]
ART = RAIZ / "app" / "artefactos"


@pytest.fixture(scope="module")
def resultados():
    return json.loads((ART / "resultados.json").read_text(encoding="utf-8"))


def test_resultados_coinciden_con_el_notebook(resultados):
    assert resultados["predictivo"]["umbral"] == pytest.approx(0.26)
    assert resultados["predictivo"]["metricas"]["Random Forest"]["ROC-AUC"] == pytest.approx(0.798, abs=0.005)
    ates = {e["metodo"]: e["ate"] for e in resultados["causal"]["estimaciones"]}
    assert ates["Regresión ajustada"] == pytest.approx(-4.41, abs=0.05)
    assert all(r["p"] > 0.05 for r in resultados["causal"]["refutaciones"])


def test_modelos_predicen_probabilidades():
    modelos = joblib.load(ART / "modelos.joblib")
    X = armar_X(paciente_a_df(60, True, 170, 95, 160, 100, 3, 1, True, False, False))
    for nombre in ["rf", "logistica"]:
        p = modelos[nombre].predict_proba(X)[0, 1]
        assert 0.5 < p < 1  # perfil de alto riesgo


@pytest.mark.parametrize("pagina", ["Inicio", "1. Explorar los datos", "2. Riesgo de un paciente",
                                    "3. ¿Y si hace ejercicio?"])
def test_paginas_sin_errores(pagina):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value(pagina).run()
    assert not at.exception
