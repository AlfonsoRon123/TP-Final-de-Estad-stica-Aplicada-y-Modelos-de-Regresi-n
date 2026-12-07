# Bitácora del proyecto (Scrum)

Cada entrada es como un "sprint": qué planeé, qué hice, qué aprendí y qué decidí.
Se escribe **mientras** trabajo, no al final.

Plantilla de cada entrada:
- **Fecha:**
- **Objetivo del sprint:**
- **Qué hice:**
- **Qué salió mal / qué aprendí:**
- **Decisiones y por qué:**
- **Próximo paso:**

---

## Entrada 1: Marco del problema e hipótesis
_Qué pregunta quiero responder, por qué elegí este dataset, quién es T, quién es Y,
y qué hipótesis (H0 / H1) voy a poner a prueba._

## Entrada 2: Matriz de supuestos y decisiones
_Tabla con cada test o modelo, el supuesto que necesita, cómo lo verifiqué,
si se cumplió y qué hice si no se cumplió._

| Técnica | Supuesto | Cómo lo chequeé | ¿Se cumple? | Decisión |
|---|---|---|---|---|
| Limpieza (Fase 0) | Los registros con valores imposibles se pierden al azar (MCAR) | Comparé % de `cardio` y `active` entre filas descartadas y conservadas | **No**: descartadas tienen 75% de enfermos vs 50% (más bien MAR) | Se eliminan igual (1.390 filas, 2%): no se puede recuperar el valor real y `active` está balanceada (82% vs 80%). Limitación declarada. |

## Entrada 3: Autopsia de experimentos fallidos (mínimo 2)
_Qué probé que NO funcionó, por qué creo que falló y qué aprendí de eso._

### Experimento fallido 1

### Experimento fallido 2

## Entrada 4: Debate causal (DAG)
_El dibujo del DAG, por qué cada flecha, qué variables controlo (confusores),
cuáles NO controlo (mediadores, colisionadores) y por qué._

## Entrada 5: Uso ético de la IA
_Qué prompts usé, en qué me ayudó la IA, qué alucinaciones o errores le detecté
y cómo los verifiqué (tests, documentación, comparando resultados)._
