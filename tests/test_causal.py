"""Pruebas de las funciones causales (src/causal.py)."""
import networkx as nx
import pytest

from src.causal import ARISTAS_DAG, cate_paciente, e_value, semaforo
from src.datos import CONFUSORES, MEDIADORES


def test_dag_es_aciclico_y_tiene_confusores():
    g = nx.DiGraph(ARISTAS_DAG)
    assert nx.is_directed_acyclic_graph(g)
    for z in CONFUSORES:
        assert g.has_edge(z, "active") and g.has_edge(z, "cardio")
    for m in MEDIADORES:
        assert g.has_edge("active", m) and g.has_edge(m, "cardio")


def test_e_value():
    assert e_value(1.0) == pytest.approx(1.0)
    assert e_value(2.0) == pytest.approx(2 + 2 ** 0.5)
    assert e_value(0.5) == pytest.approx(e_value(2.0))  # simétrico para efectos protectores


def test_semaforo():
    assert semaforo(0.40) == "pasa"
    assert semaforo(0.01) == "falla"


def test_cate_paciente_redondea_y_recorta_edad():
    grilla = {"age_years": [40, 41], "male": [1, 1], "smoke": [0, 0], "alco": [0, 0],
              "cate": [-3.0, -4.0], "inf": [-5.0, -6.0], "sup": [-1.0, -2.0], "n": [100, 120]}
    assert cate_paciente(grilla, 40.6, True, False, False) == (-4.0, -6.0, -2.0, 120)
    assert cate_paciente(grilla, 99, True, False, False)[0] == -4.0
