"""Piezas del análisis causal (Fase 4) que comparten el notebook, la app y los tests."""
import numpy as np

from src.datos import CONFUSORES, MEDIADORES

# DAG de la Fase 4: confusores -> (active, cardio); active -> mediadores -> cardio
ARISTAS_DAG = ([(z, "active") for z in CONFUSORES] + [(z, "cardio") for z in CONFUSORES]
               + [("active", m) for m in MEDIADORES] + [(m, "cardio") for m in MEDIADORES]
               + [("active", "cardio"), ("age_years", "bmi"), ("age_years", "cholesterol"),
                  ("age_years", "ap_hi"), ("bmi", "ap_hi")])


def e_value(rr: float) -> float:
    """E-value (VanderWeele y Ding) para un riesgo relativo."""
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def semaforo(p_valor: float, alfa: float = 0.05) -> str:
    """Una refutación 'pasa' si el p-valor es mayor que alfa (no hay evidencia contra el efecto)."""
    return "pasa" if p_valor > alfa else "falla"


def cate_paciente(grilla: dict, edad: float, hombre: bool, fuma: bool, alcohol: bool):
    """Efecto estimado del ejercicio (puntos %) para un perfil: (cate, IC inf, IC sup, n pacientes parecidos).

    La grilla la arma src/entrenar.py promediando el CATE del Causal Forest en pacientes reales
    del mismo sexo, tabaco y alcohol y edad parecida."""
    edades = np.asarray(grilla["age_years"])
    edad = float(np.clip(round(edad), edades.min(), edades.max()))
    for i in range(len(edades)):
        if (edades[i] == edad and grilla["male"][i] == int(hombre) and grilla["smoke"][i] == int(fuma)
                and grilla["alco"][i] == int(alcohol)):
            return grilla["cate"][i], grilla["inf"][i], grilla["sup"][i], grilla["n"][i]
    raise KeyError("perfil no encontrado en la grilla")
