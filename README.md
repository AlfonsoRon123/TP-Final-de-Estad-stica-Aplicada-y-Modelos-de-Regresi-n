# TP Integrador Final: Actividad física y enfermedad cardiovascular

**Materia:** Estadística Avanzada y Modelos de Regresión (EAyMR 2026)
**Autor:** Alfonso Ron
**Deploy de la app:** _(pendiente: va el link cuando la publiquemos)_

## Pregunta de investigación
¿Hacer actividad física (**T = `active`**) reduce la probabilidad de tener enfermedad
cardiovascular (**Y = `cardio`**), una vez que controlamos por los confusores
(edad, sexo, peso, presión, colesterol, glucosa, tabaco, alcohol)?

## Dataset
Cardiovascular Disease Dataset (Kaggle), archivo `cardio_train.csv`.
~70.000 pacientes, separado por `;`. Va en `data/raw/` (ver `data/raw/LEEME.md`).

**El CSV no está en el repo** (lo excluye el `.gitignore`). Para correr el proyecto:
1. Bajalo de Kaggle: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
2. Descomprimí y poné `cardio_train.csv` en `data/raw/`.

## Estructura del proyecto
```
TP_Integrador_Cardio/
├── data/
│   ├── raw/            datos originales, NO se modifican nunca
│   └── processed/      datos limpios que genera el notebook
├── notebooks/
│   └── TP_Integrador_Final.ipynb   el análisis completo, fase por fase
├── src/                funciones reutilizables (las usan el notebook y la app)
├── app/
│   └── app.py          web app (Streamlit) con los 3 módulos
├── tests/              pruebas automáticas de las funciones de src/
├── reports/figures/    gráficos exportados para las slides
├── slides/             presentación de la defensa oral (PDF)
├── BITACORA.md         diario Scrum con las 5 entradas obligatorias
├── requirements.txt    librerías necesarias
└── .gitignore          lo que git NO tiene que subir
```

## Cómo correrlo
```bash
python -m venv .venv
.venv\Scripts\activate          # en Windows
pip install -r requirements.txt
jupyter notebook notebooks/TP_Integrador_Final.ipynb
streamlit run app/app.py         # para la web app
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
