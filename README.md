# TP Integrador Final: Actividad física y enfermedad cardiovascular

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://alfonsoron123-tp-final-de-estad-stica-aplicada-y--appapp-nvnplq.streamlit.app/)
[![Quality Gate](https://github.com/AlfonsoRon123/tp-final-de-estad-stica-aplicada-y-modelos-de-regresi-n/actions/workflows/quality-gate.yml/badge.svg)](https://github.com/AlfonsoRon123/tp-final-de-estad-stica-aplicada-y-modelos-de-regresi-n/actions/workflows/quality-gate.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![DoWhy · EconML](https://img.shields.io/badge/causal-DoWhy%20%C2%B7%20EconML-6f42c1)
![Estilo: ruff](https://img.shields.io/badge/estilo-ruff-261230)

**Materia:** Estadística Avanzada y Modelos de Regresión (EAyMR 2026)
**Autor:** Alfonso Ron
**Web app (pública):** https://alfonsoron123-tp-final-de-estad-stica-aplicada-y--appapp-nvnplq.streamlit.app/

## Equipo y roles Scrum
El TP se hizo de forma **individual**, así que los cuatro roles del enunciado los cubre la misma persona:

| Rol | Responsable | Qué hizo en este TP |
|---|---|---|
| Project Lead & Scrum Master | Alfonso Ron | Partió el trabajo en sprints por fase (rebanadas verticales), definió la pregunta y lleva la `BITACORA.md`. Nada entra a `main` sin el veredicto de QA. |
| Backend & ML / Causal Engineer | Alfonso Ron | Notebook, `src/` (limpieza, modelos, DAG, DoWhy, EconML) y artefactos serializados (`joblib`, `json`). |
| Frontend & UI/UX Engineer | Alfonso Ron | Web app en Streamlit (`app/app.py`) con los 3 módulos. |
| QA & Validation Engineer | Alfonso Ron | Tests con `pytest`, estilo con `ruff`, workflow **Quality Gate** en GitHub Actions y veredicto `[APROBADO]`/`[BLOQUEADO]` en cada Pull Request. |

## Pregunta de investigación
¿Hacer actividad física (**T = `active`**) reduce la probabilidad de tener enfermedad
cardiovascular (**Y = `cardio`**), una vez que controlamos por los confusores
(edad, sexo, peso, presión, colesterol, glucosa, tabaco, alcohol)?

## Cómo funciona (diagrama)
```mermaid
flowchart LR
    A[data/raw/cardio_train.csv<br>Kaggle] --> B[src/datos.py<br>limpieza + IMC]
    B --> C[notebooks/TP_Integrador_Final.ipynb<br>Fases 1 a 4]
    B --> D[src/entrenar.py<br>modelos + resultados]
    D --> E[app/artefactos/<br>modelos.joblib + resultados.json]
    E --> F[app/app.py<br>Streamlit: Explorar · What-Is · What-If]
    G[tests/ + ruff] -. Quality Gate .-> F
```

## Dataset
Cardiovascular Disease Dataset (Kaggle), archivo `cardio_train.csv`.
~70.000 pacientes, separado por `;`. Va en `data/raw/` (ver `data/raw/LEEME.md`).

**El CSV no está en el repo** (lo excluye el `.gitignore`). Para correr el proyecto:
1. Bajalo de Kaggle: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
2. Descomprimí y poné `cardio_train.csv` en `data/raw/`.

## Cómo reproducirlo paso a paso
Requiere Python 3.13 (es con el que se corrió todo).
```bash
# 1. Clonar el repo y entrar
git clone https://github.com/AlfonsoRon123/tp-final-de-estad-stica-aplicada-y-modelos-de-regresi-n.git
cd tp-final-de-estad-stica-aplicada-y-modelos-de-regresi-n

# 2. Crear el entorno e instalar las versiones fijadas
python -m venv .venv
.venv\Scripts\activate          # en Windows  (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 3. Poner cardio_train.csv en data/raw/ (ver arriba)

# 4. Correr el notebook de punta a punta (o en Jupyter: Kernel > Restart & Run All)
jupyter nbconvert --to notebook --execute --inplace notebooks/TP_Integrador_Final.ipynb

# 5. (Opcional) Regenerar los modelos y resultados de la web app
python -m src.entrenar             # todo (tarda unos minutos)
python -m src.entrenar --parcial   # solo exploración, PCA y calibración (rápido)

# 6. Levantar la web app en tu compu
streamlit run app/app.py

# 7. Quality Gate: estilo y tests
ruff check src app tests
pytest -q
```

## Estructura del proyecto
```
├── data/
│   ├── raw/            CSV original de Kaggle (NO se sube, ver data/raw/LEEME.md)
│   └── processed/      datos limpios que genera el notebook
├── notebooks/
│   └── TP_Integrador_Final.ipynb   el análisis completo, fase por fase
├── src/
│   ├── datos.py        carga, limpieza y matriz de variables (las usan notebook, app y tests)
│   ├── causal.py       DAG, E-value, semáforo de refutaciones, CATE de un perfil
│   ├── explicar.py     explicación local de un paciente, rango entre árboles y proyección PCA
│   └── entrenar.py     reentrena los modelos y genera app/artefactos/
├── app/
│   ├── app.py          web app (Streamlit) con los 3 módulos
│   ├── artefactos/     modelos entrenados + resultados (la app no necesita el CSV)
│   └── requirements.txt  librerías mínimas para el deploy
├── tests/              pruebas automáticas (pytest): limpieza, dimensiones, sin fuga de datos, calibración, app
├── .github/            workflow Quality Gate (ruff + pytest) y plantilla de PR con veredicto QA
├── reports/figures/    gráficos exportados para las slides
├── slides/             presentación de la defensa oral (PDF)
├── BITACORA.md         diario Scrum con las 5 entradas obligatorias
├── ruff.toml           reglas de estilo PEP 8
└── requirements.txt    librerías con versiones fijadas para todo el proyecto (notebook incluido)
```

## La web app
Tres secciones, más una portada:
1. **Explorar los datos:** distribuciones por grupo, tasa de enfermedad por categoría, correlaciones (Pearson y Spearman)
   y PCA (scree plot, loadings, pacientes en el plano PC1-PC2 con **filtros** por edad, sexo y actividad, y
   **proyección de un paciente nuevo**).
2. **Riesgo de un paciente (What-Is):** se cargan los datos de una persona y el Random Forest (o la logística)
   da su probabilidad de enfermedad (calibrada: se muestra la curva de calibración), el rango entre los árboles del
   bosque, un semáforo según el umbral por costos (26%) y **qué variables le suben o bajan el riesgo a ese paciente**.
   Abajo: torneo de modelos, curva ROC, curva de calibración, importancia por permutación y odds ratios. **Simulador combinado:** para ese mismo perfil muestra
   cuánto cambiaría el riesgo si empezara a hacer actividad física (efecto del Causal Forest).
3. **¿Y si hace ejercicio? (What-If):** DAG, ATE con 5 métodos (ingenua, regresión, G-computation, IPW, Double ML),
   CATE por perfil y política «a quién recomendar», semáforo de refutaciones de DoWhy, E-value y soporte común.

La app **no** usa el CSV: lee `app/artefactos/modelos.joblib` y `app/artefactos/resultados.json`, que solo tienen
modelos y resúmenes. Para regenerarlos (con el CSV en `data/raw/`):
```bash
python -m src.entrenar
```

## Fases (rúbrica)
| Fase | Tema | Puntos |
|---|---|---|
| 1 | Inferencia y ANOVA | 15 |
| 2 | Regresión (Gauss-Markov) y PCA | 15 |
| 3 | Torneo de modelos ML y calibración | 20 |
| 4 | Causalidad y Causal ML (DoWhy, EconML) | 25 |
| 5 | Scrum y Bitácora | 10 |
| 6 | Deploy, código y defensa | 15 |
