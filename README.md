# TP Integrador Final: Actividad física y enfermedad cardiovascular

**Materia:** Estadística Avanzada y Modelos de Regresión (EAyMR 2026)
**Autor:** Alfonso Ron
**Web app (pública):** https://alfonsoron123-tp-final-de-estad-stica-aplicada-y--appapp-nvnplq.streamlit.app/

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
├── data/
│   ├── raw/            CSV original de Kaggle (NO se sube, ver data/raw/LEEME.md)
│   └── processed/      datos limpios que genera el notebook
├── notebooks/
│   └── TP_Integrador_Final.ipynb   el análisis completo, fase por fase
├── src/
│   ├── datos.py        carga, limpieza y matriz de variables (las usan notebook, app y tests)
│   ├── causal.py       DAG, E-value, semáforo de refutaciones, CATE de un perfil
│   └── entrenar.py     reentrena los modelos y genera app/artefactos/
├── app/
│   ├── app.py          web app (Streamlit) con los 3 módulos
│   ├── artefactos/     modelos entrenados + resultados (la app no necesita el CSV)
│   └── requirements.txt  librerías mínimas para el deploy
├── tests/              pruebas automáticas (pytest)
├── reports/figures/    gráficos exportados para las slides
├── slides/             presentación de la defensa oral (PDF)
├── BITACORA.md         diario Scrum con las 5 entradas obligatorias
└── requirements.txt    librerías para todo el proyecto (notebook incluido)
```

## La web app
Tres secciones, más una portada:
1. **Explorar los datos:** distribuciones por grupo, tasa de enfermedad por categoría, correlaciones y PCA
   (scree plot, loadings, pacientes en el plano PC1-PC2).
2. **Riesgo de un paciente (What-Is):** se cargan los datos de una persona y el Random Forest (o la logística)
   da su probabilidad de enfermedad, con semáforo según el umbral por costos (26%). Abajo: torneo de modelos,
   curva ROC, importancia por permutación y odds ratios. **Simulador combinado:** para ese mismo perfil muestra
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
