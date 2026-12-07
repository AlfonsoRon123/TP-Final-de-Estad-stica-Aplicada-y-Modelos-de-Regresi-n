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

**Estado (07/12/2026):** notebook completo (Fases 0 a 4, ensayo crítico y conclusiones), web app publicada con los 3 módulos,
tests y Quality Gate funcionando. Queda la defensa oral. Esta bitácora se actualiza al cerrar cada sprint.

**Roles Scrum:** el TP es individual, así que Alfonso Ron cubre los cuatro roles (Project Lead & Scrum Master,
Backend & ML/Causal Engineer, Frontend & UI/UX Engineer y QA & Validation Engineer). Cada entrada lleva la firma del rol responsable.

---

## Entrada 1: Marco del problema e hipótesis

- **Fecha:** 06/12/2026 a 07/12/2026 (sprint 1: elección de dataset, estructura y Fase 0)
- **Objetivo del sprint:** definir la pregunta, elegir un dataset que sirva para las 5 fases y dejar los datos limpios.

**Pregunta de investigación (causal):** ¿hacer actividad física reduce la probabilidad de tener enfermedad
cardiovascular, una vez que tenemos en cuenta las demás características del paciente?

- **Tratamiento T:** `active` (1 = hace actividad física, 0 = sedentario).
- **Resultado Y:** `cardio` (1 = tiene enfermedad cardiovascular, 0 = no).
- **Posibles confusores:** edad, sexo, peso/IMC, altura, colesterol, glucosa, fumar, alcohol.

**Por qué este dataset (Cardiovascular Disease, Kaggle):**
- Datos reales de exámenes médicos: 70.000 pacientes y 11 variables útiles (cumple N ≥ 1.500 y ≥ 10 variables).
- Mezcla de tipos de variables: continuas (edad, peso, presión), ordinales (colesterol, glucosa) y binarias (fuma, active, cardio).
- Tiene un tratamiento y un resultado naturales para la parte causal, y confusores medidos.
- `cardio` está balanceada 50/50, lo que sirve para el torneo de modelos de la Fase 3.

**Hipótesis de trabajo:**
- **Asociación (Fase 1):** H₀: el % de enfermos es igual en activos y sedentarios. H₁: es distinto.
- **Causal (Fase 4):** H₀: el efecto causal promedio (ATE) de `active` sobre `cardio` es 0. H₁: es distinto de 0
  (esperamos que sea negativo: el ejercicio reduciría el riesgo).

**Qué hice:**
- Estructura del repo (data, notebooks, src, app, tests), README y requirements.
- Fase 0: carga, diccionario de variables, limpieza de valores imposibles (se conservó el 98% de los datos) y EDA.
- Fase 1: test de asociación T-Y, búsqueda de confusores y ANOVA.
- Fase 2A (07/12/2026): regresión lineal de la presión sistólica (`ap_hi`) con diagnóstico de supuestos, outliers y regularización.
- Revisión de la Fase 2A: el cuerpo del notebook se recortó a lo que responde la pregunta (fórmula, gráfico de coeficientes,
  supuestos y conclusiones). Los chequeos de robustez (HC3 vs clásico, influyentes/Huber, Ridge/Lasso, nota de la glucosa)
  pasaron al **Anexo A** al final del notebook, y la teoría larga quedó en `docs/Resumen_TP.md`.
- Fase 2B (07/12/2026): PCA de las 6 variables continuas, ajustado solo en Train (split 80/20 estratificado, reutilizable en la Fase 3).
- Fase 3 (07/12/2026): torneo de 4 modelos (logística, Naive Bayes, árbol podado, Random Forest) con 5-fold CV estratificada en Train y evaluación final única en Test.
- Fase 4 (07/12/2026): DAG, criterio backdoor, regresión ajustada, G-computation, IPW, DoWhy con 3 refutaciones, E-value y Double ML (LinearDML y CausalForestDML).
- Sección 5: conclusiones generales del notebook.

**Resultados clave hasta ahora:**
- Activos: 48,5% de enfermos; sedentarios: 53,3%. Diferencia −4,7 puntos (IC 95%: −5,7 a −3,8), χ² p ≈ 7·10⁻²³,
  pero V de Cramér = 0,04 (asociación débil).
- Activos y sedentarios son muy parecidos en todas las demás variables (todos los efectos con T son d < 0,05, V < 0,03).
- Regresión de la presión: R² = 0,133. Ceteris paribus suben la presión el colesterol (+4,3 y +6,3 mmHg), ser hombre (+3,3),
  el IMC (+0,75 por punto) y la edad (+0,42 por año). **`active` no se asocia con la presión** (coef. 0,10, p = 0,50):
  el posible efecto del ejercicio sobre `cardio` no parecería pasar por la presión (insumo para el DAG).
- PCA: 3 componentes (Kaiser λ > 1) explican el 81%. PC1 (40%) = carga cardiometabólica (peso, IMC y presiones), más alta
  en enfermos (+0,6 vs −0,6 en Test); PC2 (22%) = cuerpo vs presión; PC3 ≈ altura. Las nubes de enfermos y sanos se superponen.
- Torneo (Test): Random Forest ROC-AUC 0,798 > logística 0,792 > árbol podado 0,775 > Naive Bayes 0,766. Logística: `active`
  OR = 0,79 (IC 0,75 a 0,83), asociación ajustada. Umbral por costos (FN = 3 × FP): 0,26; recall sube de 0,69 a 0,91 y el costo
  total baja de 7.933 a 6.017. Variable más importante (permutación): presión alta. `active` casi no ayuda a predecir.
- **Efecto causal (ATE):** ≈ −4,4 puntos porcentuales (regresión −4,41 [−5,3; −3,5]; G-computation −4,40; IPW −4,45;
  LinearDML −4,36 [−5,27; −3,45]) vs −4,74 crudo. Pasa las 3 refutaciones de DoWhy. E-value 1,40 (frágil a confusión oculta).

**Próximo paso:** web app con los 3 módulos y slides de la defensa.

**Firma:** Alfonso Ron, Project Lead & Scrum Master.

---

## Entrada 2: Matriz de supuestos y decisiones
_Tabla con cada técnica, el supuesto que necesita, cómo lo verifiqué, si se cumplió y qué hice._

| Técnica | Supuesto | Cómo lo chequeé | ¿Se cumple? | Decisión |
|---|---|---|---|---|
| Limpieza (Fase 0) | Los registros con valores imposibles se pierden al azar (MCAR) | Comparé % de `cardio` y `active` entre filas descartadas y conservadas | **No**: descartadas tienen 75% de enfermos vs 50% (más bien MAR) | Se eliminan igual (1.390 filas, 2%): no se puede recuperar el valor real y `active` está balanceada (82% vs 80%). Limitación declarada. |
| Limpieza (Fase 0) | Rangos clínicos fijados antes de mirar cuántas filas se pierden | Rangos definidos en la tabla del paso 3 antes de contar | Sí | Evita "acomodar" el criterio al resultado. |
| Chi-cuadrado (`active` vs `cardio` y confusores categóricos) | Frecuencias esperadas ≥ 5 en todas las celdas | Tabla de esperados en el notebook (mínima ≈ 6.674 en la tabla principal) | Sí | Chi-cuadrado de independencia + V de Cramér como tamaño de efecto. |
| Tests de 2 grupos (edad, altura) | Normalidad aproximada | Triangulación: skew −0,31 y 0,02, curtosis, Q-Q | Sí (skew en [−1, 1]) | t de Welch + IC 95% + d de Cohen. |
| Test de 2 grupos (peso) | Normalidad aproximada | Skew 0,99 (justo en el límite), Q-Q con cola derecha | Dudoso | Se hicieron **t de Welch y Mann-Whitney**: coinciden, la conclusión es robusta. |
| Test de 2 grupos (IMC) | Normalidad aproximada | Skew 1,35, curtosis 4,5, cola derecha en el Q-Q | **No** | Mann-Whitney (no paramétrico, usa rangos). |
| Tests de 2 grupos | Igualdad de varianzas | Levene (p < 0,05 en todos los contrastes vs `cardio`) | No siempre | Se usa siempre **t de Welch** (no supone varianzas iguales) en vez del t de Student clásico. |
| Normalidad en general | Que el test de Shapiro-Wilk sea útil | Shapiro sobre las 4 continuas | **No sirve con N ≈ 68.000**: rechaza todo, incluso altura (skew 0,02) | Se decide por triangulación, no por Shapiro (ver entrada 3). |
| ANOVA edad ~ colesterol | Normalidad de los **residuos** | Skew −0,28, curtosis −0,79, Q-Q de residuos | Sí | Se puede usar la versión paramétrica. |
| ANOVA edad ~ colesterol | Igualdad de varianzas entre los 3 grupos | Levene: p ≈ 10⁻¹⁰¹ | **No** | **ANOVA de Welch + post-hoc Games-Howell**. ANOVA clásico y Kruskal-Wallis solo como comparación (los tres coinciden). |
| Todos los tests | Muchas comparaciones inflan el error tipo I | ~20 tests; Bonferroni α/20 = 0,0025 | Parcial | Las conclusiones principales se mantienen; varias diferencias minúsculas según `active` dejarían de ser significativas. Se reporta siempre tamaño de efecto. |
| Regresión: elección de Y | Y continua | `ap_hi` es continua (mmHg) | Sí | Regresión lineal de la presión. Se excluyen `ap_lo` (misma medición) y `cardio` (consecuencia, no causa). |
| Regresión (modelo 1) | No multicolinealidad (VIF < 5) | VIF con peso, altura e IMC juntos | **No**: peso 83, IMC 78, altura 23 | Se deja solo el IMC (combina peso y altura). Modelo final: todos los VIF entre 1,0 y 1,4. |
| Regresión (modelo final) | Linealidad | Gráfico residuos vs predichos | Sí (rayas por redondeo de la presión) | Se mantiene el modelo lineal. |
| Regresión | Homocedasticidad | Breusch-Pagan: p ≈ 10⁻²²² ; desvío del residuo de 13 a 18 mmHg según lo predicho | **No** | Errores estándar robustos **HC3**. Ninguna conclusión cambió. |
| Regresión | Normalidad de residuos | Jarque-Bera p ≈ 0; skew 0,90; curtosis 5,1; Q-Q con cola derecha | Parcial (skew OK, colas pesadas) | Aceptable por N grande y TCL; colas pesadas declaradas como limitación. |
| Regresión | Independencia | Durbin-Watson = 2,02 | Sí (rango 1,5 a 2,5) | Sin cambios. |
| Regresión | Sin puntos que dominen el ajuste | Residuo estudentizado, leverage y Cook | 764 outliers, 4.493 con Cook > 4/n, pero Cook máx. 0,006 (ninguno > 0,5) | Son casos reales: no se borran. Con y sin ellos, y con Huber, las conclusiones se mantienen. |
| Regularización | ¿Hace falta Ridge/Lasso? | RidgeCV y LassoCV sobre el modelo 1, estandarizado | No hace falta | Coeficientes casi iguales a MCO; Lasso no anula ninguna. Con 68.586 filas y 12 variables sobran datos. Se usa MCO + HC3. |
| PCA | Variables en la misma escala | StandardScaler antes del PCA | Sí | Sin estandarizar dominaría la variable con números más grandes (presión, peso). |
| PCA | No filtrar información de Test (data leakage) | Escalador y PCA con `fit` solo en Train; Test solo `transform` | Sí | Split 80/20 estratificado por `cardio`, `random_state=42`; se reusa en la Fase 3. |
| PCA | Elegir cuántos componentes | Codo, Kaiser (λ > 1), varianza acumulada 70-90% | Codo poco claro; Kaiser y acumulada coinciden | 3 componentes (81%). |
| Torneo (Fase 3) | Test no se usa para ajustar nada | Hiperparámetros con CV en Train; umbral con predicciones OOB de Train | Sí | Test se usa una sola vez para la tabla final. |
| Torneo | Clases balanceadas en cada pliegue | StratifiedKFold (5) | Sí (49,5% en Train y Test) | No hace falta `class_weight`. |
| Naive Bayes | Independencia condicional de las variables | Presión alta y baja muy correlacionadas | **No** | Probabilidades sobreconfiadas (Brier 0,234): se calibra con isotónica (Brier 0,196). |
| Árbol (CART) | No sobreajustar | Árbol sin límite: 15.263 hojas, acierto Train 1,00, AUC CV 0,64 | **No** | Poda por costo-complejidad con CV: 7 hojas, AUC CV 0,78. |
| Umbral de decisión | Errores con el mismo costo (umbral 0,5) | En salud, un falso negativo es peor | **No** | Costo FN = 3 × FP → umbral 0,26 (teórico 0,25). |
| Importancia de variables | MDI no sesgada | Comparación MDI (Train) vs permutación (Test) | **No**: `ap_lo` 0,16 por MDI y 0,004 por permutación | Se reporta permutación en Test como referencia. |
| Causal: ajuste | Criterio backdoor | DAG + `identify_effect` de DoWhy | Sí: Z = {edad, sexo, fuma, alcohol} | Se ajusta solo por Z; los mediadores (IMC, colesterol, glucosa, presión) no, para estimar el efecto total. |
| Causal: positividad | 0,05 ≤ e(Z) ≤ 0,95 | Rango del propensity score | Sí (0,79 a 0,86) | IPW sin recortar pesos. |
| Causal: consistencia entre métodos | Regresión e IPW difieren < 15% | Comparación directa | Sí (1,1%) | No hace falta revisar soporte común. |
| Causal: sin confusores ocultos | No verificable con datos | E-value | Frágil (1,40) | Se declara como limitación principal; conclusión prudente. |
| Causal: estabilidad | El efecto no depende de un artefacto | Refutaciones DoWhy (causa común aleatoria, placebo, subconjunto 80%) | Sí (p 0,41; 0,47; 0,40) | Semáforo verde en las tres. |
| Selección de confusores | Que la estadística alcance para elegirlos | Dos filtros: asociado con T y con Y | No alcanza | Sexo entra por teoría aunque no pasó los filtros; colesterol, glucosa y peso/IMC pueden ser **mediadores**: se decide con el DAG en la Fase 4. |

**Firma:** Alfonso Ron, Backend & ML Engineer (revisó: QA & Validation Engineer).

---

## Entrada 3: Autopsia de experimentos fallidos (mínimo 2)
_Qué probé que NO funcionó, por qué creo que falló y qué aprendí de eso._

### Experimento fallido 1: decidir normalidad con Shapiro-Wilk
- **Qué probé:** usar Shapiro-Wilk para decidir si cada variable continua es normal.
- **Qué pasó:** rechazó la normalidad en **todas**: edad (p ≈ 10⁻⁷⁷), altura (p ≈ 10⁻⁴⁴), peso y IMC.
  Pero la altura tiene asimetría 0,02, o sea que es prácticamente simétrica. Además scipy avisa que con N > 5.000
  el p-valor ni siquiera es exacto.
- **Por qué falló:** con 68.586 datos el test tiene tanta potencia que detecta desvíos minúsculos que no afectan
  a los tests que vamos a usar (y por el Teorema Central del Límite las medias se comportan como normales igual).
- **Qué aprendí / qué cambié:** la normalidad se decide por **triangulación** (asimetría en [−1, 1], curtosis y Q-Q,
  mirando las colas), como pide la cátedra. El experimento quedó en el notebook (sección 1.2).

### Experimento fallido 2: ANOVA clásico para edad según colesterol
- **Qué probé:** comparar la edad media entre los 3 niveles de colesterol con el ANOVA clásico de un factor.
- **Qué pasó:** los residuos eran razonablemente normales, pero el test de Levene dio p ≈ 10⁻¹⁰¹:
  el grupo de colesterol "muy alto" tiene menos dispersión (desvío 5,8 vs 6,8 años).
- **Por qué falló:** el ANOVA clásico supone que las varianzas de todos los grupos son iguales, y acá no lo son.
- **Qué aprendí / qué cambié:** seguí el árbol de decisión y usé **ANOVA de Welch + Games-Howell**. El ANOVA clásico
  quedó solo como comparación. Esta vez las conclusiones coincidieron, pero no siempre pasa.

### Experimento fallido 3: regresión con peso, altura e IMC a la vez
- **Qué probé:** un primer modelo de la presión con las tres variables de tamaño corporal.
- **Qué pasó:** VIF de 83 (peso), 78 (IMC) y 23 (altura), muy por encima del límite de 10.
- **Por qué falló:** el IMC se calcula con el peso y la altura, así que las tres cuentan la misma historia y el modelo
  no puede separar el efecto de cada una (coeficientes inestables).
- **Qué aprendí / qué cambié:** me quedé solo con el IMC. Probé también Ridge y Lasso como alternativa: con tantos datos
  casi no cambian nada, así que sacar las variables redundantes fue la solución más simple e interpretable.

### Experimento fallido 4: árbol de decisión sin podar
- **Qué probé:** un árbol de clasificación sin límite de profundidad.
- **Qué pasó:** 15.263 hojas, acierto en Train de prácticamente 100%, pero ROC-AUC de 0,64 en validación cruzada (peor que todos los demás).
- **Por qué falló:** memorizó Train (overfitting), cada hoja casi es un paciente.
- **Qué cambié:** poda por costo-complejidad eligiendo α con 5-fold CV: 7 hojas y ROC-AUC 0,78.

### Problema técnico: pandas 3 bloqueado en Windows
- **Qué pasó:** al instalar las librerías en el `.venv`, Smart App Control de Windows bloqueó pandas 3.x.
- **Qué cambié:** fijé `pandas<3` en `requirements.txt`. El notebook corre completo con Python 3.12 y pandas 2.3.

**Firma:** Alfonso Ron, Backend & ML Engineer.

---

## Entrada 4: Debate causal (DAG)
_El dibujo del DAG, por qué cada flecha, qué variables controlo (confusores),
cuáles NO controlo (mediadores, colisionadores) y por qué._

- **Fecha:** 07/12/2026 (sprint de la Fase 4)

**El DAG que usamos** (está dibujado en la sección 4.1 del notebook):
- `active` → `cardio` (el efecto que queremos medir).
- **Confusores** (causan el ejercicio y la enfermedad): edad, sexo, fuma, alcohol → `active` y → `cardio`.
- **Mediadores** (el ejercicio los cambia y ellos cambian el riesgo): `active` → IMC, colesterol, glucosa, presión → `cardio`.
- Además: edad → IMC, colesterol y presión; IMC → presión.

**Por qué cada decisión:**
- **Edad y sexo:** el ejercicio no los puede cambiar, y los dos influyen en el riesgo cardíaco y en los hábitos. Confusores seguros.
  El sexo entra por teoría aunque en la Fase 1 no pasó los filtros estadísticos.
- **Fuma y alcohol:** son hábitos que se suelen tomar como previos o paralelos al ejercicio (mismo "estilo de vida") y afectan el
  riesgo. Los tratamos como confusores.
- **IMC, colesterol, glucosa y presión:** el ejercicio los puede bajar, así que están **en el camino** del efecto. Si los ajustamos,
  estimaríamos solo el efecto directo y "borraríamos" parte del efecto total. **No se ajustan.**
- **Colisionadores:** no hay ninguno medido (por ejemplo, "estar internado" sería uno si estuviera en los datos). No se ajustan nunca.

**Debate (lo que no es seguro):**
- Un colesterol alto podría ser **causa** de empezar a hacer ejercicio (indicación médica). Ahí sería confusor, no mediador.
  Lo chequeamos: ajustando también por los "mediadores" el efecto queda igual (−4,47 vs −4,41 puntos, Anexo A.8), así que esta
  duda **no cambia la conclusión**.
- En la Fase 2 vimos que `active` no se asocia con la presión, y el efecto ajustado por mediadores no cambia: en estos datos el
  ejercicio **no parece actuar a través** de IMC, colesterol, glucosa o presión.
- Faltan confusores importantes (dieta, nivel socioeconómico, estrés). El **E-value de 1,40** dice que uno moderado alcanzaría para
  explicar el efecto. Por eso la conclusión causal es **prudente**.

**Resultado:** ATE ≈ −4,4 puntos (de ~53% a ~49% de enfermedad), consistente en 5 métodos y en las 3 refutaciones.
El CATE (CausalForestDML) sugiere más beneficio en hombres (−5,3) y fumadores (−6,3) y menos en menores de 45 (−2,9), con cautela.

**Firma:** Alfonso Ron, Causal Engineer.

---

## Entrada 5: Uso ético de la IA
_Qué prompts usé, en qué me ayudó la IA, qué alucinaciones o errores le detecté
y cómo los verifiqué (tests, documentación, comparando resultados)._

**Cómo usé la IA (Claude):**
- El TP lo hicimos **en conjunto con la IA, punto por punto**: primero le pedí que leyera el sitio de la materia y el enunciado
  y que armara un mapa de qué hay que hacer en cada fase.
- Elegimos juntos el dataset entre varias opciones que cumplieran los requisitos.
- Avanzamos **sección por sección**: en cada paso definíamos qué hacer, la IA proponía el código y la explicación teórica,
  yo corría el notebook, revisaba los resultados y decidíamos juntos antes de pasar al siguiente punto
  (por ejemplo, recortar la Fase 2 y mandar lo secundario a un anexo).
- Ejemplos de prompts: "hagamos la carpeta y creá los archivos", "hagamos la fase 1 explicando cada concepto con su fórmula",
  "agregá un gráfico", "andá completando la bitácora a medida que avanzamos".

**Errores de la IA detectados y cómo los verifiqué:**
- **Afirmación sobre el sexo:** en un resumen se había dicho que todas las variables daban asociadas a `cardio`.
  Al contrastarlo con la salida del notebook se corrigió: el sexo **no** es significativo vs `cardio` (p = 0,065),
  y fumar y alcohol son significativos pero con efecto mínimo (V de Cramér 0,016 y 0,009).
- **Comparaciones múltiples:** la primera versión de las conclusiones decía que con Bonferroni "todo se mantiene".
  Al revisar los p-valores contra α/20 = 0,0025 se vio que varias diferencias según `active` (edad, altura, IMC,
  colesterol, glucosa) dejarían de ser significativas, y se corrigió el texto.
- **Versiones de librerías:** en un script de prueba, el código de la IA usaba nombres de columnas de pingouin de versiones viejas
  (`p-unc`); en pingouin 0.7 se llama `p_unc`. Se detectó al correr el código y se ajustó.
- **Código que no terminaba:** en la Fase 2, la función de statsmodels para el residuo estudentizado externo no terminó
  en más de 4 minutos con 68.586 filas y hubo que cortarla. Se reemplazó por la fórmula directa (a partir del residuo
  estudentizado interno), que da lo mismo en menos de un segundo.
- **Textos exagerados:** la primera redacción de la Fase 2 decía que, sin los puntos influyentes, los coeficientes
  "casi no cambian", y que Ridge y Lasso daban coeficientes "casi idénticos". Al comparar con las tablas se ajustó: el
  coeficiente de sexo baja de 3,3 a 2,7 (cambia poco pero no "nada") y Ridge reparte algo del efecto entre peso, altura e IMC.
- **Archivos que se "volvían atrás":** varias veces apareció en la carpeta una versión vieja del notebook. Primero la IA lo atribuyó
  a Jupyter guardando encima, pero al comparar los archivos byte a byte se vio que era su propia herramienta de copia, que a veces
  mandaba una copia vieja. Se corrigió (nombre de archivo nuevo en cada copia y verificación con md5 después de copiar).
- **No asumir:** el dataset no dice qué código de `gender` es cada sexo. En vez de suponerlo, se verificó con los
  datos (el grupo 2 mide ~8,6 cm más → 2 = hombre).

- **Calibración exagerada (detectada por un test):** al agregar la curva de calibración a la web, la IA escribió que "los dos
  modelos están bien calibrados". El test nuevo `test_probabilidades_calibradas` (tolerancia de 5 puntos por tramo) falló
  para la logística: se aparta hasta ~6 puntos en los extremos. Se corrigió el texto de la app y el test quedó con 5 puntos
  para el Random Forest y 8 para la logística.
- **Ejemplo de Simpson que no era:** para el ensayo crítico (4.7) la IA esperaba que el efecto "protector" de fumar se diera
  vuelta al ajustar por sexo y edad. Al correrlo, el signo **no** cambia (−2,9 crudo, −1,8 ajustado). En vez de forzar el
  ejemplo, se explicó como lo que probablemente es (causalidad inversa y dato autodeclarado) y la paradoja de Simpson se
  mostró con una simulación donde la verdad es conocida.

**Cómo verifico en general:** el notebook tiene que correr completo (*Restart & Run All*) en mi `.venv`;
cada número que aparece en un texto o resumen lo comparo contra la salida de la celda correspondiente.

**Firma:** Alfonso Ron, QA & Validation Engineer.

---

## Resumen Scrum del proyecto

Cada fase del TP se trabajó como un sprint corto: objetivo, trabajo, revisión (correr el notebook entero y verificar números)
y retrospectiva (qué falló y qué cambiamos, registrado en las entradas 2, 3 y 5).

| Sprint | Fecha | Objetivo | Entregable | Revisión |
|---|---|---|---|---|
| 1 | 06/12/2026 | Elegir dataset y armar el repo | Estructura, README, requirements | Repo en GitHub |
| 2 | 07/12/2026 | Fase 0: carga, limpieza y EDA | Secciones 0.1 a 0.5 | Notebook corre entero |
| 3 | 07/12/2026 | Fase 1: inferencia y ANOVA | Sección 1 + entradas 1, 2, 3 y 5 | Números verificados contra salidas |
| 4 | 07/12/2026 | Fase 2: regresión y PCA | Secciones 2.0 a 2.8 + Anexo A | Recorte del cuerpo a pedido (lo secundario al anexo) |
| 5 | 07/12/2026 | Fase 3: torneo de modelos | Secciones 3.1 a 3.9 | Test usado una sola vez |
| 6 | 07/12/2026 | Fase 4 y conclusiones | Secciones 4.0 a 4.6 y 5 + entrada 4 | Refutaciones en verde |
| 7 | 07/12/2026 | Web app y deploy | App con 3 módulos en Streamlit Cloud, `src/` modular, tests | 14 tests en verde, app pública |
| 8 | 07/12/2026 | Auditoría contra el enunciado y Quality Gate | KDE y Pearson/Spearman, independencia en Naive Bayes, OOB vs CV con `max_features`, ensayo crítico (4.7), explicación por paciente y calibración en la app, README y requirements fijados, `ruff` + GitHub Actions | 20 tests en verde, `ruff` sin errores, notebook corre entero, PR con veredicto QA |

### Quality Gate (puerta de calidad)
Antes de integrar cualquier cambio a `main`, el rol de **QA & Validation** revisa:
1. `ruff check src app tests` sin errores (estilo PEP 8, reglas en `ruff.toml`).
2. `pytest -q` en verde: limpieza de datos, dimensiones de las matrices, **sin fuga de datos** (el escalador y el PCA
   vieron solo los 54.868 pacientes de Train), funciones causales, calibración del modelo (< 5 puntos por tramo) y que
   cada página de la app corra sin errores.
3. El notebook corre de punta a punta (*Restart & Run All*).
4. Los números de textos, bitácora y app coinciden con las salidas del notebook.

Los puntos 1 y 2 corren solos en GitHub Actions (`.github/workflows/quality-gate.yml`) en cada push y en cada PR.
El veredicto queda escrito en el Pull Request como `[APROBADO]` o `[BLOQUEADO]` (plantilla en `.github/pull_request_template.md`).

**Retrospectiva general:** lo que mejor funcionó fue ir **paso por paso** y verificar cada número contra la salida del notebook antes
de escribir conclusiones. Lo que cambiaríamos: definir el formato corto (teoría breve + anexo) desde el principio, en vez de recortar
después de la Fase 2.
