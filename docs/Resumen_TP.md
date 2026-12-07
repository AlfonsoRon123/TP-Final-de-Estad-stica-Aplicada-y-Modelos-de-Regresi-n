---
title: "Resumen de estudio del TP Integrador"
subtitle: "Actividad física y enfermedad cardiovascular · Estadística Avanzada y Modelos de Regresión 2026"
author: "Alfonso Ron"
toc-title: "Índice"
lang: es
---

> **Cómo usar este resumen.** Está armado con las preguntas que fui haciendo mientras hacíamos el TP,
> en formato **pregunta → respuesta**, de lo más básico a lo más avanzado. Cada fórmula tiene
> explicado qué es cada símbolo. Al final hay una sección de **preguntas para el oral** para practicar.
> Se va actualizando a medida que avanza el TP.
>
> **Estado:** Fases 0 (datos), 1 (inferencia y ANOVA), 2 (regresión lineal y PCA) y 3 (torneo de modelos) terminadas. Faltan las Fases 4 a 6.

# 0. Mapa del TP: qué se hace en cada fase

| Fase | Tema | Puntos | Qué se hace, en una frase |
|---|---|---|---|
| **0** | Datos | (base de todo) | Cargar el dataset, limpiar errores (duplicados, valores imposibles) y mirar los datos (EDA). |
| **1** | Inferencia y ANOVA | 15 | Tests de hipótesis: ¿hay asociación entre ejercicio y enfermedad? ¿quiénes son los posibles confusores? |
| **2** | Regresión y PCA | 15 | Modelo lineal (mínimos cuadrados), chequear sus supuestos, outliers, multicolinealidad, regularización y reducir variables con PCA. |
| **3** | Torneo de modelos | 20 | Comparar modelos que **predicen** `cardio` (logística, Naive Bayes, árbol, Random Forest) con un protocolo justo y elegir el mejor. |
| **4** | Causalidad | 25 | Dibujar el DAG y estimar el **efecto causal** del ejercicio controlando confusores (DoWhy, refutaciones, Double ML). |
| **5** | Scrum y bitácora | 10 | Diario del proyecto: decisiones, supuestos, experimentos fallidos, DAG y uso de la IA. |
| **6** | Deploy y defensa | 15 | Publicar la app (Streamlit), código prolijo con tests, y la defensa oral. |

**La idea que une todo:** la Fase 1 ve **si hay relación**, la 2 y la 3 **modelan y predicen**, y la 4 responde
la pregunta de verdad: **¿el ejercicio causa menos enfermedad?**

# 1. La pregunta del TP

### ¿Qué quiero averiguar?

**¿Hacer actividad física reduce la probabilidad de tener enfermedad cardiovascular?**

Usamos el *Cardiovascular Disease Dataset* de Kaggle: datos de unos 70.000 pacientes.

### ¿Qué son T, Y y los confusores?

| Rol | Variable | Qué es |
|---|---|---|
| **T** (tratamiento, la "causa" que estudio) | `active` | ¿hace actividad física? 0 = no, 1 = sí |
| **Y** (resultado, el "efecto") | `cardio` | ¿tiene enfermedad cardiovascular? 0 = no, 1 = sí |
| **Confusores** | edad, sexo, peso, altura, fuma, alcohol | cosas que pueden influir **a la vez** en hacer ejercicio y en enfermarse |
| **Posibles mediadores** | presión, colesterol (y quizás glucosa, peso) | cosas que podrían estar **en el camino** entre el ejercicio y la enfermedad |

Se le dice "tratamiento" aunque nadie lo haya "recetado": en estadística causal, T es simplemente
la variable cuyo efecto queremos medir.

### ¿Qué variables tiene el dataset?

| Variable | Significado | Codificación | Tipo |
|---|---|---|---|
| `age` | edad | en **días** (la pasamos a años) | numérica continua |
| `gender` | sexo | 1 = mujer, 2 = hombre | categórica (2 valores) |
| `height` | altura | cm | numérica |
| `weight` | peso | kg | numérica |
| `ap_hi` | presión sistólica ("la alta") | mmHg | numérica |
| `ap_lo` | presión diastólica ("la baja") | mmHg | numérica |
| `cholesterol` | colesterol | 1 normal, 2 alto, 3 muy alto | categórica **ordinal** (con orden) |
| `gluc` | glucosa | 1 normal, 2 alto, 3 muy alto | categórica ordinal |
| `smoke` | fuma | 0 / 1 | binaria |
| `alco` | toma alcohol | 0 / 1 | binaria |
| `active` | hace actividad física | 0 / 1 | binaria (**T**) |
| `cardio` | enfermedad cardiovascular | 0 / 1 | binaria (**Y**) |

**Ojo:** que colesterol esté guardado como número (1, 2, 3) no lo convierte en cantidad.
"Colesterol 2" no es "el doble" de "colesterol 1": son **categorías con orden**.

Además creamos una variable nueva, el **IMC** (índice de masa corporal):
$$\text{IMC} = \frac{\text{peso (kg)}}{\text{altura (m)}^2}$$
porque 80 kg no significan lo mismo en alguien de 1,60 m que en alguien de 1,90 m.

### ¿Y si resulta que el ejercicio NO baja la enfermedad? ¿El TP pierde el objetivo?

**No.** En el TP se evalúa **el método** (si hiciste bien el análisis), **no el resultado**. Un científico no elige
la respuesta: la descubre. Hay tres escenarios posibles al final de la Fase 4, y **los tres sirven**:

| Escenario | Qué pasaría | Cómo se cuenta en el oral |
|---|---|---|
| **1. El efecto se mantiene** | al controlar confusores sigue habiendo ~4-5 puntos menos de enfermedad en los activos | "la asociación resistió el control de confusores: hay evidencia de un efecto causal (débil)" |
| **2. El efecto desaparece** | al controlar confusores la diferencia se va a 0 | "la diferencia cruda era **confusión**: venía de otras variables, no del ejercicio". Es un resultado **muy bueno** para el oral: muestra que entendiste por qué asociación ≠ causalidad |
| **3. No hay efecto desde el principio** | no hubiera aparecido diferencia | se discute por qué: `active` es **sí/no autodeclarado**, no mide intensidad ni frecuencia, y eso puede esconder un efecto real |

**"No encontré efecto" es una conclusión válida** si el análisis está bien hecho y se explican las limitaciones.

**¿Qué es lo más probable en nuestro TP?** El **escenario 1**: como activos y sedentarios son casi iguales en todos
los confusores observados, es esperable que el efecto cambie poco al ajustar.

# 2. Confusores: por qué no alcanza con comparar dos variables

### ¿Qué es un confusor?

Un **confusor** es una variable que influye **al mismo tiempo** en la causa (T) y en el resultado (Y).
Si no la tenemos en cuenta, nos hace ver una relación que en realidad es de otra cosa.

**Ejemplo clásico:** los días que se venden más helados también hay más personas ahogadas.
¿Los helados ahogan gente? No: el **calor** hace que se vendan más helados **y** que más gente vaya a nadar.
El calor es el confusor.

```
        calor
       /     \
      v       v
  helados   ahogados      (helados y ahogados se mueven juntos, pero uno no causa el otro)
```

**En nuestro TP:** la **edad** podría ser un confusor. Las personas mayores hacen menos ejercicio
**y** se enferman más del corazón. Entonces, si los sedentarios fueran mucho más viejos que los activos,
veríamos más enfermedad en los sedentarios aunque el ejercicio no hiciera nada.

```
          edad
         /    \
        v      v
   active ---> cardio     (¿cuánto de la diferencia es del ejercicio y cuánto de la edad?)
```

### ¿Por qué comparar solo 2 variables (active vs cardio) no alcanza?

Porque esa comparación mezcla dos cosas: el efecto real del ejercicio **más** el efecto de todo lo que
viene "pegado" al ejercicio (edad, peso, hábitos...). Eso es **asociación**, no **causalidad**.
"Asociación no es causalidad" es la frase que más se repite en la materia.

### ¿Cómo se controla un confusor?

1. **Estratificar:** comparar activos vs sedentarios **dentro** de cada grupo de edad
   (por ejemplo, solo entre personas de 50 a 55 años). Así la edad no puede "meterse".
   Problema: con muchos confusores a la vez, los grupos quedan con muy poca gente.
2. **Regresión logística** (se ve en Fase 3 y 4): un modelo que estima el efecto de T **manteniendo fijos**
   los confusores:
   $$\log\left(\frac{p}{1-p}\right) = \beta_0 + \beta_1\,\text{active} + \beta_2\,\text{edad} + \beta_3\,\text{sexo} + \dots$$
   - $p$ = probabilidad de estar enfermo.
   - $\frac{p}{1-p}$ = los **odds** ("chances"): cuántas veces es más probable estar enfermo que sano.
     Si $p = 0{,}5$, los odds son 1 (mitad y mitad).
   - $\beta_0$ ("beta cero") = el punto de partida (intercepto).
   - $\beta_1$ = cuánto cambia el log de los odds por ser activo, **con los demás confusores fijos**.
   - $e^{\beta_1}$ = el **odds ratio (OR)**: cuántas veces se multiplican los odds de enfermarse por ser activo.
     OR = 1 → no hay efecto; OR < 1 → el ejercicio "protege"; OR > 1 → aumenta el riesgo.
     Ejemplo: OR = 0,85 → los activos tienen odds de enfermarse un 15% menores.
3. **Propensity score / matching** (Fase 4): se calcula, para cada persona, la probabilidad de ser activa
   según sus características (edad, sexo, peso...). Después se compara a cada activo con un sedentario
   "gemelo" que tenía la misma probabilidad. Es como armar a mano un experimento donde los grupos son iguales
   en todo salvo en el ejercicio.

### ¿Qué diferencia hay entre un confusor y un mediador?

- **Confusor:** está **antes** de T y causa tanto T como Y (edad → ejercicio, edad → enfermedad).
  **Hay que ajustar por él.**
- **Mediador:** está **en el medio** del camino: T → mediador → Y. Por ejemplo,
  ejercicio → baja la presión → baja el riesgo cardíaco. Si ajustamos por la presión, le "sacamos"
  al ejercicio justamente parte de su efecto. Para el **efecto total**, **no** se ajusta por mediadores.

Las estadísticas **no pueden** distinguir uno de otro: eso se decide con conocimiento del tema y
un dibujo llamado **DAG** (grafo de flechas causales), que hacemos en la Fase 4.
La edad y el sexo son confusores "seguros" (el ejercicio no te cambia la edad ni el sexo).
Colesterol, glucosa y peso son dudosos: podrían ser confusores o mediadores.

# 3. Los datos: carga y limpieza (Fase 0)

### ¿Qué encontramos al cargar los datos?

- **70.000 filas** (pacientes) y **13 columnas** (variables). El archivo usa `;` como separador.
- **No hay celdas vacías** (ningún NaN).
- La edad venía en **días**: la dividimos por 365,25 para pasarla a años (el ,25 por los bisiestos).

### ¿Qué limpiamos?

1. **24 filas duplicadas** (todos los valores iguales): las sacamos para que ese paciente no "vote dos veces".
2. **1.390 filas con valores imposibles** (2% del total). Reglas fijadas **antes** de mirar cuánto se perdía:

| Variable | Rango aceptado |
|---|---|
| presión alta `ap_hi` | 70 a 250 mmHg |
| presión baja `ap_lo` | 40 a 150 mmHg |
| la baja tiene que ser menor que la alta | siempre |
| altura | 120 a 220 cm |
| peso | 30 a 200 kg |

Había presiones negativas, de 16.020, personas de 55 cm... Son **errores de carga**, no outliers.
No los corregimos a mano porque no podemos adivinar el valor real.

**Quedan 68.586 pacientes** (98% del original).

### ¿Qué diferencia hay entre un outlier y un valor imposible?

- **Outlier legítimo:** raro pero posible (una presión de 200). Se queda.
- **Valor imposible:** no puede existir (presión negativa). Se trata como dato faltante.

### ¿Qué son MCAR, MAR y MNAR?

Son las tres formas en que pueden faltar datos (o, en nuestro caso, estar mal). Importan porque deciden
si borrar filas es inocente o si **sesga** (deforma) los resultados.

| Tipo | Nombre | Qué significa | Ejemplo |
|---|---|---|---|
| **MCAR** | *Missing Completely At Random* | falta **totalmente al azar**, no depende de nada | se cayó café sobre algunas planillas al azar |
| **MAR** | *Missing At Random* | depende de **otra variable que sí vemos** | a los pacientes cardíacos les toman más mediciones, y ahí se equivoca más el que carga |
| **MNAR** | *Missing Not At Random* | depende **del propio valor que falta** | la gente con presión muy alta no quiere que se la anoten |

Solo con **MCAR** borrar filas es totalmente inocente.

### ¿Qué pasó en nuestro TP?

Comparamos las filas descartadas contra las que quedaron:

| | descartadas | se quedan |
|---|---|---|
| % enfermos (`cardio`) | **75%** | 50% |
| % activos (`active`) | 82% | 80% |

Los errores aparecen mucho más en enfermos → **no es MCAR**. Lo más probable es **MAR**
(depende de algo observable: ser paciente cardíaco).

**Decisión:** las borramos igual porque (a) son solo el 2%, (b) no hay forma de recuperar el valor real,
y (c) `active` está casi igual repartida (82% vs 80%), así que no debería torcer mucho el efecto.
Lo dejamos escrito como **limitación** en la bitácora.

# 4. La variable `active`

### ¿Cómo se midió la actividad física?

Es **autodeclarada** (el paciente dice "sí" o "no") y es **binaria**: no sabemos cuánto ejercicio,
de qué tipo ni desde cuándo. Alguien que camina 10 minutos y un maratonista cuentan igual.

### ¿Está balanceada?

Aproximadamente **80% activos y 20% sedentarios**. Está desbalanceada, pero con ~13.500 sedentarios
hay casos de sobra en los dos grupos para comparar.

### ¿Qué limitaciones tiene? (buena pregunta de oral)

- La gente puede mentir o exagerar ("sí, hago ejercicio").
- Es sí/no: pierde toda la información de intensidad y frecuencia.
- Es una foto de un momento: quizás los enfermos **dejaron** de hacer ejercicio **porque** se enfermaron
  (causalidad inversa).

`cardio` en cambio está casi perfecto **50/50** (49,5% enfermos).

# 5. Forma de las variables: asimetría y normalidad

### ¿Qué es la asimetría (skewness)?

Mide si la "campana" del histograma está **torcida**:

- **0** = simétrica (como la campana normal).
- **Positiva** = cola larga hacia la **derecha** (pocos valores muy altos; ej. gente con mucho sobrepeso).
- **Negativa** = cola larga hacia la **izquierda**.

**Regla de la cátedra:** si la asimetría está **entre −1 y 1**, la variable es "aceptablemente simétrica".

### ¿Qué valores dieron?

| Variable | Asimetría | ¿Entre −1 y 1? |
|---|---|---|
| altura | 0,02 | sí (casi perfecta) |
| edad | −0,31 | sí |
| presión baja | 0,32 | sí |
| presión alta | 0,93 | sí, pero cerca del límite |
| peso | 0,99 | justo en el límite |
| IMC | 1,35 | **no**: cola a la derecha |

Además, las presiones se ven "en escalones" (120, 130, 140...) porque los médicos **redondean** al anotar.

### ¿Qué es la curtosis?

Mide qué tan "pesadas" son las colas comparadas con la normal: 0 = como la normal;
positiva = más valores extremos de lo esperado.

### ¿Por qué no usamos el test de Shapiro-Wilk para ver si es normal?

El test de Shapiro-Wilk tiene $H_0$: "los datos son normales". Con 68.000 datos, el test tiene tanta
"lupa" que **rechaza la normalidad por diferencias minúsculas** que no importan en la práctica.
Por eso la cátedra pide **triangular**: mirar la asimetría, la curtosis y el **gráfico Q-Q**
(si los puntos siguen la recta, la variable se parece a una normal; mirar sobre todo las puntas).

### ¿Qué es el Teorema Central del Límite (TCL) y por qué nos salva?

Dice que, con muestras grandes, **la media** se comporta como una normal **aunque los datos no lo sean**.
Como los tests t y ANOVA trabajan con medias, con grupos de miles de pacientes son robustos
aunque la variable no sea perfectamente normal (mientras la asimetría no sea extrema).

### Entonces, ¿qué test elijo según la asimetría?

| Asimetría | Test para 2 grupos |
|---|---|
| entre −1 y 1 | **t de Welch** (paramétrico) |
| cerca de 1 | hago **los dos** y comparo; si coinciden, la conclusión es robusta |
| fuera de [−1, 1] | **Mann-Whitney** (no paramétrico) |

### ¿Cómo se lee esa tabla de "regla de decisión"?

La tabla responde: **para comparar una variable numérica entre 2 grupos (activos vs sedentarios),
¿qué test uso?** Y la respuesta depende de qué tan torcida (asimétrica) sea la variable.

**Primero, las dos familias de tests:**

- **Paramétrico (t de Welch):** compara las **medias** de los dos grupos. Funciona bien cuando la
  variable tiene forma de campana más o menos simétrica. Si la variable tiene una cola larga
  (unos pocos valores enormes), esos extremos "tiran" de la media y el test se puede engañar.
- **No paramétrico (Mann-Whitney):** no usa los valores, usa las **posiciones**. Ordena a todos de menor
  a mayor (1°, 2°, 3°...) y mira si un grupo tiende a estar más arriba en la fila. A una persona de 200 kg
  le da la misma posición "último" que si pesara 130 kg, así que **los extremos no lo engañan**.

**Fila por fila:**

1. **Asimetría entre −1 y 1 → t de Welch.** La variable es casi simétrica, la media la representa bien
   y además, con miles de datos, el TCL nos cubre. Usamos **Welch** (y no el t de Student clásico) porque
   **no supone que los dos grupos tengan la misma dispersión**: es la opción segura.
   *En el TP:* **edad** (−0,31) y **altura** (0,02).
2. **Asimetría cerca de 1 → hago los dos.** Estoy en la zona gris: no sé bien cuál corresponde.
   Si el t de Welch y el Mann-Whitney **dan la misma conclusión**, la conclusión es **robusta**
   (no depende del test que elegí) y me quedo tranquilo. Si no coincidieran, confío más en Mann-Whitney.
   *En el TP:* **peso** (0,99): los dos tests coincidieron.
3. **Asimetría fuera de [−1, 1] → Mann-Whitney.** La cola es tan larga que la media ya no es confiable;
   mejor comparar posiciones. *En el TP:* **IMC** (1,35), con cola a la derecha (gente con mucho sobrepeso).

**Frase para el oral:** *"Elegí el test según la forma de la variable: si la asimetría estaba entre −1 y 1
usé t de Welch, que compara medias sin suponer varianzas iguales; si estaba fuera, Mann-Whitney, que usa
rangos y no lo afectan los extremos; y en el límite, como el peso, hice los dos y como coincidieron
la conclusión es robusta."*

# 6. Tests de hipótesis: las ideas básicas

### ¿Para qué sirve un test de hipótesis?

Tenemos una **muestra** (68.586 pacientes), pero queremos conclusiones sobre la **población**
(todas las personas parecidas). Cualquier diferencia que vemos en la muestra podría ser **azar**.
El test responde: **¿esta diferencia es demasiado grande para ser solo azar?**

### ¿Qué son H₀ y H₁?

Un test es como un juicio:

- $H_0$, **hipótesis nula**: "no pasa nada" (no hay diferencia, no hay relación). Es el "acusado es inocente".
- $H_1$, **hipótesis alternativa**: "sí pasa algo".

Arrancamos suponiendo que $H_0$ es verdad y vemos si los datos son **demasiado raros** para creerla.

### ¿Qué es el p-valor?

Es la respuesta a: **"si no pasara nada ($H_0$ verdadera), ¿qué probabilidad habría de ver datos tan extremos
como los míos, o más, solo por azar?"**

- p **chico** (menor que α) → mis datos serían muy raros si no pasara nada → **rechazo $H_0$**.
- p **grande** → mis datos son compatibles con "no pasa nada" → **no rechazo $H_0$**
  (no prueba que $H_0$ sea verdad: solo que no tengo evidencia en contra).
- **Error clásico:** el p-valor **NO** es "la probabilidad de que $H_0$ sea verdadera".

### ¿Qué es α (alfa)?

El **umbral** que fijo **antes** de mirar los datos. Uso α = 0,05: si p < 0,05, rechazo $H_0$.
Significa aceptar equivocarme el 5% de las veces que rechazo una $H_0$ que era verdadera.

### ¿Qué errores puedo cometer?

| | $H_0$ es verdad | $H_0$ es falsa |
|---|---|---|
| Rechazo $H_0$ | **Error tipo I** (falso positivo), probabilidad α | acierto |
| No rechazo $H_0$ | acierto | **Error tipo II** (falso negativo), probabilidad β |

### ¿Qué es un intervalo de confianza (IC) del 95%?

Un rango de valores plausibles para el valor real en la población. Si repitiera el estudio muchas veces,
el 95% de los intervalos armados así contendrían el valor real.
**Si el IC de una diferencia no incluye el 0, la diferencia es significativa.**

### ¿Qué es el tamaño de efecto y por qué importa tanto en este TP?

El p-valor dice **si** hay diferencia; el tamaño de efecto dice **cuán grande** es.
Con muestras enormes como la nuestra, **casi todo da significativo** aunque la diferencia sea minúscula.
Por eso **siempre** reporto los dos. **Significativo ≠ importante.**

| Medida | Para qué | Chico | Mediano | Grande |
|---|---|---|---|---|
| d de Cohen | diferencia de 2 medias | 0,2 | 0,5 | 0,8 |
| V de Cramér | relación entre categóricas | 0,1 | 0,3 | 0,5 |
| η² (eta cuadrado) | ANOVA | 0,01 | 0,06 | 0,14 |

### ¿Paramétrico o no paramétrico?

- **Paramétricos** (t, ANOVA): comparan **medias**; suponen forma aproximadamente normal. Son más potentes si se cumple.
- **No paramétricos** (Mann-Whitney, Kruskal-Wallis): **ordenan** los datos y comparan posiciones (rangos).
  No suponen normalidad y no les afectan los outliers.

# 7. ¿Qué test uso? Depende del tipo de variables

### ¿Qué es un "grupo"?

Un **grupo** sale de una columna **categórica**: cada valor distinto arma un grupo.

- `active` arma 2 grupos: activos y sedentarios.
- `cholesterol` arma 3 grupos: normal, alto, muy alto.

Una columna **numérica** (edad, peso) **no** arma grupos: es lo que **medimos y comparamos** entre grupos.

### ¿Cuando hago un test, tengo que tener dos variables?

**Sí, en casi todos.** Un test casi siempre pregunta si **dos variables están relacionadas**:
una **categórica**, que arma los grupos, y otra, que es lo que **medimos** en cada grupo.
El test elegido depende del **tipo** de cada una:

| Variable 1 (arma los grupos) | Variable 2 (lo que mido) | Test | Ejemplo del TP |
|---|---|---|---|
| categórica con **2** grupos | numérica | **t de Welch** o **Mann-Whitney** | `active` y edad |
| categórica con **3 o más** grupos | numérica | **ANOVA** o **Kruskal-Wallis** | colesterol y edad |
| categórica | categórica | **chi-cuadrado** | `active` y `cardio` |

**La excepción:** el **t de una muestra** usa **una sola variable** y la compara contra un número fijo
que elijo yo ($\mu_0$). Ejemplo: "¿la edad media de los pacientes es 50 años?". En el TP no lo usamos.

### ¿Y si una variable es simétrica y la otra asimétrica? ¿Qué test uso?

Depende de qué tipo son las dos:

- **Una categórica y una numérica** (el caso más común del TP): la asimetría **solo se mira en la numérica**,
  porque la categórica no tiene "forma" (son grupos, no números). Se mira la numérica **dentro de cada grupo**:
  si en un grupo es simétrica y en el otro está torcida, conviene ir por **Mann-Whitney** (o hacer los dos y comparar).
- **Dos categóricas:** **chi-cuadrado siempre**. Acá la asimetría no existe, solo se cuentan casos.
- **Dos numéricas** (ej. edad y presión): se usa una **correlación**.
  - **Pearson**, si las dos son más o menos simétricas (mide relación en línea recta).
  - **Spearman**, si **al menos una** está torcida. Es la versión con rangos (posiciones), igual que Mann-Whitney.

**Regla general:** si **alguna** de las variables numéricas está torcida, usá la versión **no paramétrica** (con rangos).

### Colesterol tiene 3 clases: ¿no habría que usar ANOVA para `active` vs `cholesterol`?

**No.** El test **no lo decide la cantidad de clases, lo decide el tipo de las variables.**

- El **ANOVA** necesita una variable **numérica** para **promediar** en cada grupo. Ejemplo: **edad** según colesterol
  (promedio de edad en el grupo 1, en el 2 y en el 3).
- En `active` vs `cholesterol` las **dos son categóricas**: no hay nada para promediar. Lo que se hace es **contar**
  cuántos pacientes hay en cada combinación, en una tabla de **2 × 3**:

| | colesterol 1 | colesterol 2 | colesterol 3 |
|---|---|---|---|
| sedentario | conteo | conteo | conteo |
| activo | conteo | conteo | conteo |

Contar en una tabla cruzada → **chi-cuadrado**.

**¿Dónde se notan las 3 clases?** En los **grados de libertad**: $gl = (2-1)(3-1) = 2$ (en la tabla de la salida
del notebook, colesterol y glucosa tienen gl = 2; las binarias, gl = 1).

**Resumen para no confundirse:**

| Lo que mido | Grupos | Test |
|---|---|---|
| numérica | 2 grupos | t de Welch / Mann-Whitney |
| numérica | 3 o más grupos | ANOVA / Kruskal-Wallis |
| categórica (cuento) | cualquier cantidad de clases | chi-cuadrado |

**Lectura de esa tabla del TP (filtro a):** smoke, alco, cholesterol y gluc dan **significativas**, pero la V de Cramér
va de **0,006 a 0,025**: diferencias **mínimas**. Activos y sedentarios son casi iguales en esas variables
(otra vez el efecto "N gigante").

### Tabla para elegir el test

| Qué quiero comparar | Ejemplo del TP | Test paramétrico | Test no paramétrico |
|---|---|---|---|
| una media contra un valor fijo | ¿la edad media es 50? | t de una muestra | Wilcoxon |
| numérica entre **2 grupos** | edad de activos vs sedentarios | **t de Welch** | **Mann-Whitney** |
| numérica entre **3 o más grupos** | edad según colesterol (1, 2, 3) | **ANOVA** (o ANOVA de Welch) | **Kruskal-Wallis** |
| categórica vs categórica | `active` vs `cardio` | **chi-cuadrado** | (es el mismo) |
| numérica vs numérica | edad vs presión | correlación de **Pearson** | correlación de **Spearman** |
| ¿varianzas iguales? | antes de ANOVA | **Levene** | |

# 8. Los tests uno por uno

### t de una muestra: ¿la media es igual a un valor?

$$t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}$$

- $\bar{x}$ ("x barra") = media de mi muestra.
- $\mu_0$ ("mu cero") = el valor con el que comparo (ej. 50 años).
- $s$ = desvío estándar de la muestra (cuánto se alejan en promedio los datos de su media).
- $n$ = tamaño de la muestra.
- $s/\sqrt{n}$ = **error estándar**: cuánto "baila" la media por azar.
- $H_0$: $\mu = \mu_0$. $H_1$: $\mu \ne \mu_0$.

**Idea:** $t$ cuenta **cuántos errores estándar** se aleja mi media del valor que pruebo.
Si $|t|$ es más o menos mayor que 2, es poco probable que sea azar.

### t de dos muestras (Welch): ¿dos grupos tienen la misma media?

$$t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}$$

- $\bar{x}_1, \bar{x}_2$ = medias de cada grupo.
- $s_1^2, s_2^2$ = **varianzas** de cada grupo (el desvío al cuadrado).
- $n_1, n_2$ = cantidad de pacientes en cada grupo.
- **Arriba:** la diferencia que veo. **Abajo:** el ruido esperable de esa diferencia.
- $H_0$: $\mu_1 = \mu_2$. $H_1$: $\mu_1 \ne \mu_2$.
- Se llama **de Welch** porque **no supone que las varianzas sean iguales** (cada grupo usa su propia $s^2$).
  El t de Student clásico sí lo supone. Usamos **siempre Welch**: funciona bien en los dos casos.

**Ejemplo del TP: ¿activos y sedentarios tienen la misma edad?**

```python
from scipy import stats
import seaborn as sns

activos     = df_limpio[df_limpio["active"] == 1]["age_years"]
sedentarios = df_limpio[df_limpio["active"] == 0]["age_years"]

t, p = stats.ttest_ind(activos, sedentarios, equal_var=False)  # equal_var=False -> Welch
print(t, p)

# Gráfico: histograma de la edad en cada grupo
sns.histplot(data=df_limpio, x="age_years", hue="active", stat="density", common_norm=False)
```

Resultado: 53,26 vs 53,43 años, p = 0,007 (significativo) pero **d = −0,026** (nada en la práctica).

### d de Cohen: ¿cuán grande es la diferencia entre dos medias?

$$d = \frac{\bar{x}_1 - \bar{x}_2}{s_p}, \qquad s_p = \sqrt{\frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}}$$

- $s_p$ = desvío "combinado" (*pooled*) de los dos grupos.
- $d$ dice **cuántos desvíos** separan a los grupos. Menos de 0,1 es prácticamente nada.

### Mann-Whitney U: la versión con rangos

- Junta a todos los pacientes, los **ordena** de menor a mayor y les da una posición (1, 2, 3...).
- Mira si un grupo tiene sistemáticamente las posiciones más altas.
- $H_0$: si tomo un activo y un sedentario al azar, es igual de probable que cualquiera tenga el valor más alto.

$$U = R_1 - \frac{n_1(n_1+1)}{2}$$

- $R_1$ = suma de las posiciones (rangos) del grupo 1; $n_1$ = tamaño del grupo 1.
- Como usa posiciones y no valores, **un outlier gigante no lo afecta**. Lo usamos para el IMC (asimetría 1,35).

### Chi-cuadrado (χ²): ¿dos variables categóricas están relacionadas?

Se arma una **tabla cruzada** (tabla de contingencia): cuántos pacientes caen en cada combinación.
Después se compara lo **observado** con lo que **esperaría** si no hubiera relación.

$$\chi^2 = \sum_{\text{celdas}} \frac{(O - E)^2}{E}, \qquad E = \frac{\text{total de su fila} \times \text{total de su columna}}{N}$$

- $\chi$ se lee "ji" (o "chi").
- $O$ = conteo **observado** en cada celda.
- $E$ = conteo **esperado** si no hubiera relación ($H_0$ cierta).
- $N$ = total de pacientes. $\sum$ = "sumar en todas las celdas".
- Cuanto más se alejan los observados de los esperados, más grande es $\chi^2$ y más chico el p-valor.
- **Supuesto:** todos los esperados $E \ge 5$.
- $H_0$: las variables son **independientes**. $H_1$: no lo son.
- Tamaño de efecto: **V de Cramér** (0 = nada, 1 = relación perfecta).

**Ejemplo del TP: `active` vs `cardio`**

```python
import pandas as pd
from scipy import stats

tabla = pd.crosstab(df_limpio["active"], df_limpio["cardio"])   # tabla cruzada (observados)
chi2, p, gl, esperados = stats.chi2_contingency(tabla)
print(tabla); print(esperados); print(chi2, p)
```

| | sano | enfermo |
|---|---|---|
| sedentario (observado) | 6.302 | 7.187 |
| sedentario (esperado) | 6.815 | 6.674 |
| activo (observado) | 28.350 | 26.747 |
| activo (esperado) | 27.837 | 27.260 |

Hay **más sedentarios enfermos** de lo esperado (7.187 vs 6.674) y **menos activos enfermos** (26.747 vs 27.260).
χ² = 97, p ≈ 7·10⁻²³ → rechazo $H_0$.

**Diferencia de proporciones con IC 95%:**
$$(\hat p_1 - \hat p_0) \pm 1{,}96\sqrt{\frac{\hat p_1(1-\hat p_1)}{n_1} + \frac{\hat p_0(1-\hat p_0)}{n_0}}$$

- $\hat p_1$ ("p sombrero uno") = % de enfermos entre activos; $\hat p_0$ = entre sedentarios.
- $n_1, n_0$ = tamaño de cada grupo.
- 1,96 = el valor de la normal que deja el 95% en el medio.

### ¿Cómo se lee la salida del chi-cuadrado, paso a paso?

La salida del notebook (activo vs cardio) tiene varias partes. Vamos una por una.

**Paso 1: la tabla observada (O).** Es simplemente **contar** cuántos pacientes hay en cada combinación:
6.302 sedentarios sanos, 7.187 sedentarios enfermos, 28.350 activos sanos, 26.747 activos enfermos.

**Paso 2: la tabla esperada (E).** Es lo que **esperaríamos ver si el ejercicio no tuviera nada que ver**
con la enfermedad. En total hay 49,5% de enfermos (33.934 de 68.586). Si no hubiera relación, en **cada**
grupo debería haber ese mismo 49,5%. Por ejemplo, de los 13.489 sedentarios esperaríamos
13.489 × 0,495 ≈ **6.674 enfermos**. La fórmula general hace exactamente eso:
$$E = \frac{\text{total de la fila} \times \text{total de la columna}}{\text{total general}} = \frac{13.489 \times 33.934}{68.586} \approx 6.674$$

**Paso 3: el χ².** Mide cuánto se alejan los observados de los esperados, sumando las 4 celdas:
$$\chi^2 = \sum \frac{(O - E)^2}{E}$$
Ejemplo con la celda sedentarios enfermos: $\frac{(7.187 - 6.674)^2}{6.674} = \frac{513^2}{6.674} \approx 39{,}4$.
Sumando las 4 celdas da **χ² ≈ 97**.

- ¿Por qué **al cuadrado**? Para que las diferencias positivas y negativas no se cancelen (todas suman).
- ¿Por qué **dividido por E**? Para que la diferencia sea **relativa**: 500 de más pesa mucho si esperaba 600,
  y poco si esperaba 60.000.

**Paso 4: los grados de libertad (gl).**
$$gl = (\text{filas} - 1) \times (\text{columnas} - 1) = (2-1)(2-1) = 1$$
Es cuántas celdas "libres" tiene la tabla: si conozco los totales y una celda, las otras 3 salen solas.
Se necesita para saber contra qué distribución comparar el χ².

**Paso 5: el p-valor = 6,91e-23.** La notación "e-23" significa "por 10 a la −23":
$0{,}0000000000000000000000691$. Es **chiquísimo**: si el ejercicio no tuviera nada que ver,
sería prácticamente imposible ver una diferencia así por azar → **rechazo $H_0$**.

**Paso 6: la V de Cramér = 0,04.**
$$V = \sqrt{\frac{\chi^2}{n \cdot (k-1)}} = \sqrt{\frac{97}{68.586 \times 1}} \approx 0{,}04$$
($n$ = total de pacientes; $k$ = el menor entre filas y columnas, acá 2). El p-valor dice que la relación
**existe**; la V dice **qué tan fuerte** es. 0,04 es **muy débil** (0,1 ya sería "chico").

**Paso 7: la diferencia con IC 95%.** Activos 48,5% enfermos, sedentarios 53,3% → **−4,7 puntos**,
IC 95% **[−5,7; −3,8]**. Como el intervalo **no incluye el 0**, la diferencia es real (no es azar).

**Paso 8: ¿entonces el ejercicio protege?** Todavía no lo podemos decir. Esto está en el **primer escalón
de la escalera de Pearl**:

1. **Asociación** (ver): "los activos se enferman menos". ← estamos acá
2. **Intervención** (hacer): "si **hago** que alguien sea activo, ¿se enferma menos?". ← Fase 4
3. **Contrafactual** (imaginar): "¿este paciente se habría enfermado si hubiera hecho ejercicio?".

**Frase para el oral:** *"Hice un chi-cuadrado porque active y cardio son categóricas. Rechacé la independencia
(p ≈ 10⁻²³): los activos tienen 4,7 puntos menos de enfermedad, IC [−5,7; −3,8]. Pero la V de Cramér es 0,04,
así que la asociación es real pero débil, y todavía es solo asociación: para hablar de causa tengo que
controlar confusores en la Fase 4."*

### ¿Qué significa "diferencia −4,7 puntos, IC 95% [−5,7; −3,8]"?

**"Puntos" (puntos porcentuales):** es la resta directa de los dos porcentajes:
48,5% (activos) − 53,3% (sedentarios) = **−4,7 puntos**. El **signo menos** dice que los activos tienen
**menos** enfermos. (No es "4,7% menos": es una resta de porcentajes, por eso se dice "puntos".)

**¿Por qué hace falta un intervalo?** Porque esos 68.586 pacientes son **una** muestra. Si tomáramos
otra muestra de la misma población, por azar daría un poco distinto: −4,5, −5,0, −4,8... El −4,7 es
nuestra **mejor estimación**, pero no sabemos el valor **verdadero** de la población exacto.

**El IC 95% es el rango donde, razonablemente, está la diferencia verdadera:** entre **5,7 y 3,8 puntos menos**.

**¿Qué significa el "95%"?** Si repitiéramos el estudio 100 veces (100 muestras distintas) y en cada una
armáramos su intervalo, **unos 95 de esos 100 intervalos atraparían el valor verdadero**. Es la confianza
en el **método**: 95% de las veces que lo uso, acierto.

**¿Cómo se calcula?**
$$\text{diferencia} \pm 1{,}96 \times EE \quad\Rightarrow\quad -4{,}7 \pm 1{,}96 \times 0{,}48 \approx -4{,}7 \pm 0{,}9$$

- $EE$ = **error estándar**: cuánto "baila" la diferencia de una muestra a otra por azar (acá ≈ 0,48 puntos;
  sale de la fórmula de la raíz de la sección del chi-cuadrado).
- 1,96 = el número de la normal que deja el 95% en el medio.
- Como tenemos muchísimos pacientes, el EE es chico y el intervalo es **angosto** (precisión alta).

**¿Por qué importa que no incluya el 0?** Dibujalo en una recta:

```
   -6      -5      -4      -3      -2      -1       0      +1
    |-------|-------|-------|-------|-------|-------|-------|
      [=======*=======]                             ^
    -5,7    -4,7    -3,8                     "no hay diferencia"
```

El 0 significa "activos y sedentarios se enferman igual". Todo el intervalo está **a la izquierda** del 0:
aun en el peor caso, los activos tienen **al menos 3,8 puntos menos** de enfermos. Entonces "no hay diferencia"
**no es un valor plausible** → la diferencia es real (no es azar).

**Contraejemplo:** si el IC hubiera sido **[−2; +1]**, incluiría el 0 (y valores positivos): la diferencia verdadera
podría ser 0, o incluso a favor de los sedentarios. No podríamos decir que hay diferencia.

**IC y p-valor dicen lo mismo... y algo más:** "el IC 95% no incluye el 0" es equivalente a "p < 0,05".
Pero el IC **además** te dice el **tamaño** de la diferencia (entre 3,8 y 5,7 puntos), y el p-valor no.
Por eso conviene reportar siempre el IC.

### ¿Por qué no hago muchos t-tests en vez de un ANOVA? (inflación de alfa)

Cada test tiene 5% de chance de falso positivo, y se van **acumulando**:

$$P(\text{al menos un falso positivo}) = 1 - (1-\alpha)^c$$

- $c$ = cantidad de comparaciones. Con 3 grupos hay 3 pares → $1 - 0{,}95^3 \approx 14\%$.
- Con 20 tests sería ≈ 64%. Esto se llama **inflación de alfa**.
- El ANOVA hace **un solo test global**. Si hago muchos tests igual, corrijo (por ejemplo **Bonferroni**: uso α / c).

### ¿Qué es ANOVA? ¿Es un test?

**Sí, es un test de hipótesis**, igual que el t. La diferencia es cuántos grupos compara:

- el **t** compara la media de **2 grupos** (activos vs sedentarios);
- el **ANOVA** compara la media de **3 o más grupos** a la vez.

El nombre viene de *ANalysis Of VAriance* (análisis de la varianza), porque para comparar medias
mira cómo se reparte la variación de los datos. Pero lo que testea son **medias**.

**Ejemplo del TP:** ¿la edad promedio es igual en los 3 niveles de colesterol?

| Colesterol | Edad media |
|---|---|
| 1 normal | 52,8 años |
| 2 alto | 53,7 años |
| 3 muy alto | 56,2 años |

- $H_0$: $\mu_1 = \mu_2 = \mu_3$ (las tres edades medias son iguales en la población).
- $H_1$: **al menos una** es distinta.

**La idea en palabras:** el ANOVA compara dos tipos de variación.

- **Variación entre grupos:** cuánto se separan las medias de los grupos entre sí (52,8 vs 53,7 vs 56,2).
- **Variación dentro de los grupos:** cuánto varían las personas **dentro** de un mismo grupo
  (en colesterol normal hay gente de 30 y de 64 años).

$$F = \frac{\text{variación entre grupos}}{\text{variación dentro de los grupos}}$$

Si las medias se separan **mucho más** de lo que varía la gente dentro de cada grupo, $F$ es grande,
el p-valor es chico y rechazo $H_0$. Si $F$ es cerca de 1, las diferencias entre grupos son del mismo
tamaño que el "ruido" normal y no rechazo.

**¿Por qué no hago 3 t-tests (1 vs 2, 1 vs 3, 2 vs 3)?** Porque cada test tiene 5% de chance de
falso positivo y se acumulan: con 3 tests, la chance de al menos un error sube a **~14%**.
El ANOVA hace **un solo test** y mantiene el error en 5%.

**¿Y después?** El ANOVA solo dice "hay alguna diferencia", no **cuál**. Para saber qué pares difieren
se hace un **post-hoc** (en el TP, **Games-Howell**): dio que **los 3 pares** son distintos.

**¿Es grande la diferencia?** El tamaño de efecto es $\eta^2 = 0{,}026$: el colesterol explica
solo ~2,6% de la variación de la edad → efecto **chico** (aunque sea significativo).

### Entonces, ¿con el ANOVA quiero ver si la edad influye en el colesterol?

**No exactamente.** El ANOVA **no dice quién causa a quién**, ni siquiera la dirección. Solo responde:
**¿los grupos de colesterol tienen distinta edad promedio?** Y la respuesta fue que sí: la edad media
sube con el colesterol (52,8 → 53,7 → 56,2).

Eso es una **relación** (asociación). Que sea "la edad la que sube el colesterol" y no al revés
lo decimos por **conocimiento del tema** (el colesterol no te puede hacer más viejo), no por el test.
**La dirección la pone el conocimiento, no el test.**

**¿Para qué sirvió en el TP?**

1. Para ver **cómo se conectan entre sí los posibles confusores** (edad y colesterol). Eso lo usamos
   en la Fase 4 para dibujar el DAG: como están relacionados, hay que tenerlos en cuenta **juntos**.
2. Porque el enunciado del TP **pide un ANOVA** (Fase 1).

### ANOVA: la fórmula completa

$$F = \frac{MS_B}{MS_W} = \frac{SS_B / (k-1)}{SS_W / (N-k)}$$

- $SS_B$ (*between*, "**entre** grupos") $= \sum_j n_j(\bar{x}_j - \bar{x})^2$: cuánto se alejan las medias de cada grupo de la media general.
- $SS_W$ (*within*, "**dentro** de los grupos") $= \sum_j \sum_i (x_{ij} - \bar{x}_j)^2$: cuánto varía cada paciente respecto de la media de su propio grupo.
- $x_{ij}$ = el paciente $i$ del grupo $j$; $\bar{x}_j$ = media del grupo $j$; $\bar{x}$ = media general.
- $k$ = cantidad de grupos; $N$ = total de pacientes; $k-1$ y $N-k$ = **grados de libertad**.
- $MS$ = "cuadrado medio" = suma de cuadrados dividida por sus grados de libertad.
- **Idea:** si la diferencia **entre** grupos es mucho más grande que el ruido **dentro** de los grupos, $F$ es grande → p chico.
- $H_0$: $\mu_1 = \mu_2 = \mu_3$. $H_1$: **al menos una** media es distinta (no dice cuál).

**Tamaño de efecto:** $\eta^2 = SS_B / SS_T$ (qué fracción de la variabilidad total explica el grupo; $SS_T = SS_B + SS_W$).

### Levene: ¿los grupos tienen la misma dispersión?

- $H_0$: las varianzas son iguales. $H_1$: al menos una es distinta.
- Si p < 0,05 → varianzas distintas → uso las versiones **de Welch**.

### ANOVA de Welch

Igual que el ANOVA, pero **no supone varianzas iguales**. Es lo que corresponde cuando Levene falla.

### Kruskal-Wallis

La versión **con rangos** del ANOVA (como Mann-Whitney, pero para 3 o más grupos). Se usa si los residuos no son normales.

### Post-hoc: ¿cuáles grupos difieren?

El ANOVA solo dice "al menos uno es distinto". El **post-hoc** compara todos los pares **corrigiendo la inflación de alfa**:

| Post-hoc | Cuándo |
|---|---|
| **Tukey HSD** | varianzas iguales |
| **Games-Howell** | varianzas distintas (va con ANOVA de Welch) |
| **Bonferroni** | general: divide α por la cantidad de comparaciones; simple pero conservador |

### Árbol de decisión de la cátedra para ANOVA

1. ¿Los **residuos** son aproximadamente normales? (residuo = cada dato menos la media de su grupo: $x_{ij} - \bar{x}_j$)
2. Si **sí** → test de Levene:
   - varianzas iguales → **ANOVA clásico + Tukey**
   - varianzas distintas → **ANOVA de Welch + Games-Howell**
3. Si **no** → **Kruskal-Wallis**

# 9. Resultados de la Fase 1

### ¿Hay asociación entre actividad física y enfermedad?

**Sí, pero débil.**

- % de enfermos: **activos 48,5%** vs **sedentarios 53,3%**.
- Diferencia: **−4,7 puntos**, IC 95% **[−5,7; −3,8]** (no incluye el 0 → significativa).
- χ² = 97, p ≈ 7·10⁻²³.
- **V de Cramér = 0,04**: asociación real pero **muy chica**.
- Esto es **asociación**, todavía no causalidad (primer escalón de la escalera de Pearl).

### ¿Contra qué se testeó cada variable: `active` o `cardio`? ¿Qué se concluye?

**Contra las dos, en dos rondas.** Como un confusor tiene que tocar **a la vez** a T y a Y,
cada variable (edad, sexo, peso, IMC, colesterol...) se testeó dos veces:

| Ronda | Segunda variable | Pregunta | Conclusión |
|---|---|---|---|
| **A** (filtro a) | `active` | ¿activos y sedentarios son distintos en esta variable? | casi todo **significativo pero minúsculo** (d < 0,05, V < 0,03): los grupos son **casi iguales** |
| **B** (filtro b) | `cardio` | ¿enfermos y sanos son distintos en esta variable? | **edad** (d = 0,49), **peso/IMC** (d ≈ 0,37) y **colesterol** (V = 0,22) pesan **fuerte** |

**Confusor = pasa las dos rondas.** Edad, peso y colesterol pasan B con fuerza, pero en A las diferencias son
tan chicas que solo pueden **confundir un poco** el efecto del ejercicio.

- **Confusores seguros:** **edad** y **sexo** (el ejercicio no los puede cambiar).
- **Dudosos:** **peso/IMC, colesterol y glucosa**: podrían ser **mediadores** (ejercicio → bajan → menos riesgo).
  Si los controlamos siendo mediadores, **borramos parte del efecto** del ejercicio. Se decide con el DAG (Fase 4).

**Frase de cierre de la Fase 1:** *"Los activos tienen 4,7 puntos menos de enfermedad, una asociación real pero débil.
Activos y sedentarios son casi iguales en edad, peso y colesterol, así que los confusores observados deberían
cambiar poco ese efecto. Los confusores seguros son edad y sexo; peso, colesterol y glucosa pueden ser mediadores,
y eso se decide con el DAG en la Fase 4."*

### "Casi todo dio significativo": ¿quiere decir que no influye en nada?

**Al revés.** "Significativo" quiere decir que **la diferencia existe** (no es azar). **No** dice que sea **grande**.
**Significativo ≠ importante.**

**¿Por qué casi todo da significativo?** Porque tenemos **68.586 pacientes**. Con tantos datos el test es como una
**balanza de laboratorio**: detecta hasta **1 gramo** de diferencia. Que la balanza note 1 gramo no quiere decir que
1 gramo importe. Ejemplo del TP: activos y sedentarios difieren en **0,2 años de edad** (unos 2 meses). Es "significativo",
pero en la práctica no le cambia nada a nadie.

**Por eso siempre se miran juntos el p-valor y el tamaño de efecto:**

| p-valor | Tamaño de efecto | Qué significa | Ejemplo del TP |
|---|---|---|---|
| chico (< 0,05) | grande o mediano | diferencia **real e importante** | edad vs `cardio` (d = 0,49) |
| chico (< 0,05) | minúsculo | diferencia **real pero despreciable** | ronda A: edad, peso, colesterol vs `active` (d < 0,05) |
| grande (≥ 0,05) | cualquiera | **no se puede afirmar** que haya diferencia | sexo vs `active` (p ≈ 0,12) |

**Conclusión para la ronda A:** esas variables **influyen muy poco** en quién es activo (no "nada", pero casi).
Por eso decimos que activos y sedentarios son **casi iguales**.

### Entonces, ¿cuáles son confusoras? ¿Todas?

**Ninguna es un confusor fuerte**, porque en la ronda A (vs `active`) todas las diferencias son mínimas.
Variable por variable, con los resultados reales del notebook:

| Variable | Ronda A: vs `active` | Ronda B: vs `cardio` | Decisión |
|---|---|---|---|
| **edad** | sí, mínima (d = −0,03) | **sí, fuerte** (d = 0,49) | **confusor** (seguro) |
| **sexo** | no (p = 0,12) | no (p = 0,065, en el borde) | **confusor por teoría** (seguro) |
| fuma | sí, mínima (V = 0,025) | sí, mínima (V = 0,016) y en dirección "rara" | candidato débil |
| alcohol | sí, mínima (V = 0,024) | sí, mínima (V = 0,009) y en dirección "rara" | candidato débil |
| peso / IMC | sí, mínima (d ≈ −0,04) | **sí, fuerte** (d ≈ 0,37 a 0,39) | **dudoso**: ¿confusor o mediador? |
| colesterol | sí, mínima (V = 0,013) | **sí, fuerte** (V = 0,22) | **dudoso**: ¿confusor o mediador? |
| glucosa | sí, mínima (V = 0,012) | sí, chica (V = 0,09) | **dudoso**: ¿confusor o mediador? |
| altura | sí, mínima (d = −0,02) | sí, mínima (d = −0,02) | irrelevante |

**¿Por qué edad y sexo son "seguros"?** Porque **el ejercicio no los puede cambiar**: nadie se vuelve más joven
ni cambia de sexo por hacer ejercicio. Entonces solo pueden estar **antes** del ejercicio → son confusores.
Al sexo lo incluimos aunque no dio significativo porque **por medicina** se sabe que influye en el riesgo cardíaco.

**¿Por qué peso, colesterol y glucosa son "dudosos"?** Porque el ejercicio **sí** puede cambiarlos:
ejercicio → baja el peso / el colesterol → baja el riesgo. En ese caso son **mediadores** (están en el camino),
y si los controlamos **borramos parte del efecto** que queremos medir.

**Los tests no pueden distinguir un confusor de un mediador** (los dos dan "asociado con T y con Y").
Eso lo decide el **DAG** en la Fase 4, con conocimiento del tema.

**Frase para el oral:** *"Ninguna variable es un confusor fuerte, porque activos y sedentarios son casi iguales.
Los confusores seguros son edad y sexo, porque el ejercicio no los cambia. Peso, colesterol y glucosa pueden ser
mediadores, y como los tests no distinguen eso, lo decido con el DAG."*

### ¿Activos y sedentarios son comparables? (filtro a)

Casi todo da "significativo", pero los efectos son **minúsculos**: todos los **d de Cohen < 0,05** y
todas las **V de Cramér < 0,03** (por ejemplo, 0,2 años de diferencia de edad). Es el efecto "N gigante".
El **sexo** ni siquiera da significativo (p ≈ 0,12). **Conclusión: los grupos son casi iguales** → buena noticia para la parte causal.

### ¿Iguales en qué? ¿Y qué quiere decir que la comparación no está "contaminada"?

**Iguales en estas características** (diferencia entre activos y sedentarios, datos del notebook):

| Característica | Activos vs sedentarios | Tamaño de la diferencia |
|---|---|---|
| edad | 53,26 vs 53,43 años (≈ 0,2 años, unos 2 meses) | d = −0,026 (nada) |
| altura | 164,4 vs 164,5 cm | d = −0,021 (nada) |
| peso | 74,0 vs 74,6 kg | d = −0,045 (nada) |
| IMC | 27,4 vs 27,6 | d = −0,038 (nada) |
| sexo | misma proporción de hombres y mujeres | p = 0,12, V = 0,006 (ni siquiera significativo) |
| fuma | casi igual | V = 0,025 (nada) |
| alcohol | casi igual | V = 0,024 (nada) |
| colesterol | casi igual | V = 0,013 (nada) |
| glucosa | casi igual | V = 0,012 (nada) |

**¿Qué es "contaminada"?** Una comparación está contaminada cuando el efecto del ejercicio **se mezcla** con el
efecto de otra cosa. **Ejemplo inventado:** si los activos tuvieran en promedio **35 años** y los sedentarios **60**,
los sedentarios se enfermarían más **por viejos**, no por no hacer ejercicio. La diferencia en `cardio` sería una
mezcla de "ejercicio + edad", y no sabríamos cuánto es de cada uno.

**En nuestro TP no pasa eso:** la edad difiere solo **2 meses** entre los grupos. Dos meses de edad no pueden explicar
4,7 puntos de diferencia en enfermedad. Lo mismo con el resto de las variables. Entonces la diferencia que vemos es
**casi toda del ejercicio** (o de cosas que **no medimos**, como dieta o nivel socioeconómico: esa es la limitación).

**Frase para el oral:** *"Activos y sedentarios son casi iguales en edad, peso, sexo, colesterol y hábitos: todas las
diferencias tienen d menor a 0,05 o V menor a 0,03. Por eso la comparación casi no está contaminada por los confusores
observados, y espero que al ajustar en la Fase 4 el efecto cambie poco. El riesgo que queda son confusores que no
están en el dataset."*

### ¿Qué variables se asocian con la enfermedad? (filtro b)

| Variable | Efecto | Lectura |
|---|---|---|
| edad | **d = 0,49** (mediano) | los enfermos tienen ~3 años más |
| peso / IMC | **d ≈ 0,37** | los enfermos pesan ~5 kg más |
| colesterol | **V = 0,22** | el más fuerte de los categóricos |
| glucosa | V = 0,09 | chico |
| fumar, alcohol | casi nulo | y en la dirección "rara" (ver abajo) |
| sexo | p ≈ 0,065 | no significativo |
| altura | d ≈ −0,02 | nada |

**La paradoja de fumar y el alcohol:** aparecen asociados a **menos** enfermedad. No es que protejan:
son datos autodeclarados (los enfermos quizás ya dejaron) o hay un confusor (los fumadores son más hombres y jóvenes).
Ejemplo perfecto de que asociación ≠ causalidad.

### ¿Qué dio el ANOVA? (edad según colesterol)

| Colesterol | Edad media |
|---|---|
| 1 normal | 52,8 años |
| 2 alto | 53,7 años |
| 3 muy alto | 56,2 años |

- Residuos aproximadamente normales (asimetría −0,28) → paso a Levene.
- **Levene p ≈ 10⁻¹⁰¹** → varianzas distintas → **ANOVA de Welch + Games-Howell**.
- Welch, ANOVA clásico y Kruskal-Wallis **coinciden**: la edad difiere según el colesterol.
- Games-Howell: **los 3 pares difieren**.
- **η² = 0,026**: efecto **chico** (el colesterol explica ~2,6% de la variación de la edad).
- Para la Fase 4: edad y colesterol están conectados (con los años sube el colesterol) → hay que ajustar por los dos juntos.

### Entonces, ¿quiénes son los confusores?

- **Seguros:** **edad** y **sexo** (el ejercicio no puede cambiarlos). El sexo no pasó los filtros, pero
  **igual lo incluimos** porque por medicina se sabe que influye: **los confusores se eligen por teoría (DAG), no solo por p-valores.**
- **Dudosos:** **colesterol, glucosa y peso/IMC**: podrían ser **mediadores** (ejercicio → baja el peso → baja el riesgo).
  Se decide con el DAG en la Fase 4.
- Como los grupos están muy balanceados, esperamos que **ajustar no cambie mucho** el efecto de −4,7 puntos.
- **Comparaciones múltiples:** hicimos ~20 tests; con Bonferroni (α/20 = 0,0025) las conclusiones principales se mantienen.

### La sección 1.6 (ANOVA) explicada en criollo, celda por celda

**¿Qué quiero saber?** Si la gente con colesterol más alto es, en promedio, más grande de edad.
Tengo 3 grupos (colesterol normal, alto y muy alto) y comparo la **edad promedio** de cada uno.

**¿Por qué me importa para el TP?** Porque edad y colesterol son mis dos "sospechosos" más fuertes de
confusor. Si están conectados entre sí, en la Fase 4 los tengo que tener en cuenta **juntos**.
Y además el enunciado pide un ANOVA.

**¿Por qué no hago 3 t-tests (1 vs 2, 1 vs 3, 2 vs 3)?** Porque cada test tiene 5% de chance de "falsa alarma",
y con 3 tests la chance de que salte al menos una sube a ~14%. El ANOVA hace **una sola pregunta** para los 3 grupos.

**Celda 1: los números de cada grupo**

| Colesterol | Edad promedio | Desvío (cuánto varía la edad) | Cantidad de personas |
|---|---|---|---|
| 1 normal | 52,8 | 6,8 | 51.426 |
| 2 alto | 53,7 | 6,6 | 9.296 |
| 3 muy alto | 56,2 | 5,8 | 7.864 |

A ojo ya se ve: **más colesterol, más edad**. El grupo 3 es unos 3,4 años mayor que el 1.
Y el grupo 3 tiene un desvío más chico (5,8): sus edades están más "apretadas".

**Celda 1 (sigue): ¿los "residuos" tienen forma de campana?** Un residuo es la edad de cada persona menos el promedio
de su grupo (cuánto se aleja cada uno de su grupo). El ANOVA pide que esos residuos tengan forma de campana.
Dio asimetría **−0,28** (dentro de −1 a 1, bien) y curtosis **−0,79** (colas un poco más "flacas" que la normal,
eso no molesta). El gráfico Q-Q se ve razonable. → **Aceptamos que tienen forma de campana.**

**Celda 1 (sigue): Levene, ¿los grupos tienen la misma dispersión?** Dio **p ≈ 10⁻¹⁰¹** (cero, en la práctica).
→ **No**, las dispersiones son distintas (justamente el grupo 3 está más apretado).
Según el árbol de la cátedra: campana sí + dispersión distinta → **ANOVA de Welch** + post-hoc **Games-Howell**.

**Celda 2: los tres ANOVA**

- **ANOVA clásico:** F = 902. Lo mostramos solo para comparar (supone dispersiones iguales, y eso no se cumple).
- **ANOVA de Welch** (el que corresponde): F = 1.112, p ≈ 0.
- **Kruskal-Wallis** (versión con rangos, de control): H = 1.752, p ≈ 0.

¿Qué es **F**? La diferencia **entre** los promedios de los grupos dividida por cuánto varía la gente **dentro** de cada
grupo. Un F de 1.000 dice que las diferencias entre grupos son muchísimo más grandes de lo que daría el azar.
**Los tres dicen lo mismo** → la conclusión es firme: la edad promedio **no es igual** en los 3 grupos.

**Celda 2 (sigue): η² = 0,026.** Es la parte de toda la variación de edades que se explica por el grupo de colesterol:
**2,6%**. El otro 97,4% depende de otras cosas. Es un efecto **chico**: la diferencia es real, pero el colesterol
"explica" poco de la edad.

**Celda 3: Games-Howell, ¿qué grupos difieren?** El ANOVA solo dice "alguno es distinto". Games-Howell compara
de a pares, sin suponer dispersiones iguales y corrigiendo la falsa alarma:

| Par | Diferencia de edad | p | ¿Difieren? | Tamaño (Hedges) |
|---|---|---|---|---|
| 1 vs 2 | 0,9 años | ≈ 0 | sí | 0,13 (chico) |
| 1 vs 3 | 3,4 años | ≈ 0 | sí | 0,51 (mediano) |
| 2 vs 3 | 2,5 años | ≈ 0 | sí | 0,40 (chico-mediano) |

**Los 3 pares son distintos**, y el salto grande está en el grupo 3 (colesterol muy alto).

**¿Qué concluyo?** La edad sube con el colesterol (52,8 → 53,7 → 56,2). Es real pero chico (η² = 0,026).
El ANOVA no dice quién causa a quién: que la edad sube el colesterol lo sé por conocimiento (el colesterol no te
hace más viejo). Para la Fase 4: edad y colesterol están conectados, así que en el DAG la flecha va de **edad → colesterol**.

**Para decirlo en el oral:** *"En la 1.6 comparé la edad promedio entre los tres niveles de colesterol. Usé ANOVA porque
son tres grupos y así evito la inflación de alfa. Los residuos tenían forma de campana pero Levene mostró que las
dispersiones eran distintas, así que usé ANOVA de Welch con Games-Howell. Dio que la edad sube con el colesterol,
de 52,8 a 56,2 años, y los tres pares difieren. Pero η² es 0,026: el efecto es chico. Me sirve para el DAG: edad y
colesterol están conectados, así que los controlo juntos."*

### Conclusión de la Fase 1 (todo junto)

1. **Hay asociación entre ejercicio y enfermedad:** los activos tienen **48,5%** de enfermos y los sedentarios **53,3%**:
   **4,7 puntos menos**, IC 95% [−5,7; −3,8], p ≈ 10⁻²³. Es **real**.
2. **Pero es débil:** V de Cramér = **0,04**.
3. **Los grupos son comparables:** activos y sedentarios son casi iguales en todo lo que medimos (d < 0,05, V < 0,03),
   así que la comparación casi no está contaminada por confusores **observados**.
4. **Lo que sí pesa en la enfermedad:** edad (d = 0,49), peso/IMC (d ≈ 0,37–0,39) y colesterol (V = 0,22).
5. **Confusores:** seguros **edad y sexo**; dudosos **peso/IMC, colesterol y glucosa** (pueden ser mediadores);
   fuma y alcohol, débiles.
6. **ANOVA:** la edad sube con el colesterol (52,8 → 53,7 → 56,2), pero el efecto es chico (η² = 0,026):
   en el DAG van conectados.
7. **Todavía es asociación, no causalidad.** Para decir que el ejercicio **causa** menos enfermedad hace falta la Fase 4.

**En una frase:** *"Los activos se enferman 4,7 puntos menos; la asociación es real pero débil, los grupos son
comparables, y falta la Fase 4 para saber si es causal."*

# 10. Fase 2 (Parte A): Regresión lineal

### ¿Qué es una regresión lineal?

Es una forma de **explicar un número a partir de otros números** con una "fórmula de recta".
Ejemplo cotidiano: el precio de un departamento depende de los metros, el barrio, los ambientes...
La regresión calcula **cuánto suma cada cosa** al precio.

En el TP explicamos la **presión alta** (`ap_hi`) de cada paciente con su edad, sexo, IMC, colesterol, etc.:

$$\text{presión}_i = \beta_0 + \beta_1\,\text{edad}_i + \beta_2\,\text{hombre}_i + \beta_3\,\text{IMC}_i + \dots + \varepsilon_i$$

| Símbolo | Qué es, en criollo |
|---|---|
| $i$ | el paciente número $i$ |
| $\beta_0$ (beta cero) | **intercepto**: el punto de partida (la presión si todas las variables valieran 0) |
| $\beta_1, \beta_2, \dots$ | **coeficientes**: cuánto cambia la presión si esa variable sube 1 unidad |
| $\varepsilon_i$ (épsilon) | **error**: todo lo que el modelo no explica (genética, estrés, sal...) |
| $\hat y_i$ (y sombrero) | la presión que **predice** el modelo |
| $e_i = y_i - \hat y_i$ | **residuo**: cuánto le erró el modelo a ese paciente (real menos predicho) |

### ¿Por qué la presión y no `cardio`?

La regresión lineal necesita una Y **numérica continua**. `cardio` es 0/1: para eso está la **logística** (Fase 3).
Además la presión es lo que más se asocia con la enfermedad, y sirve para la Fase 4: si el ejercicio bajara la presión,
la presión sería un **mediador**. Dejamos afuera `ap_lo` (sería explicar la presión con la presión) y `cardio`
(es más bien consecuencia de la presión).

### ¿Cómo elige los betas? (MCO / OLS)

**Mínimos Cuadrados Ordinarios:** busca los betas que hacen **lo más chica posible la suma de los errores al cuadrado**:
$$\min_{\beta} \sum_{i=1}^{n} (y_i - \hat y_i)^2 = \min_{\beta} \sum e_i^2$$
Al cuadrado para que los errores para arriba y para abajo no se cancelen, y para castigar más los errores grandes.
Es tirar una recta por la nube de puntos "lo más cerca posible de todos".

### ¿Qué es "ceteris paribus"?

Latín: "**lo demás constante**". Cada coeficiente se lee **manteniendo fijas las otras variables**.
Si $\beta_{\text{edad}} = 0{,}42$: *"entre dos personas del mismo sexo, IMC, colesterol..., que solo difieren en 1 año
de edad, la mayor tiene en promedio 0,42 mmHg más"*. Es la gran ventaja sobre comparar promedios sueltos.

### ¿Qué son las variables "dummy"?

El colesterol vale 1, 2 o 3 pero no es una cantidad. Entonces se parte en variables **0/1**: "¿colesterol alto?" y
"¿colesterol muy alto?". El grupo que queda sin variable (colesterol normal) es la **categoría de referencia**:
cada coeficiente dice cuánto más presión tiene ese grupo **comparado con el normal**. Igual con glucosa.
Para el sexo, `male` = 1 hombre, 0 mujer. En el código se hace con `C(variable)`.

### ¿Qué es la multicolinealidad y el VIF?

**Multicolinealidad:** cuando dos o más variables **cuentan casi la misma historia**. El IMC se calcula con el peso y la
altura: si metemos las tres, el modelo no puede separar cuánto es de cada una. *Si dos amigos siempre llegan juntos
a la fiesta, no sabés cuál trajo la torta.* Las predicciones pueden andar, pero los **coeficientes se vuelven
inestables** (y nosotros queremos interpretarlos).

**VIF** (factor de inflación de la varianza):
$$VIF_j = \frac{1}{1 - R^2_j}$$
$R^2_j$ = cuánto se puede predecir la variable $j$ con **las demás X**. Si nada → VIF ≈ 1 (perfecto).
Si casi todo → VIF enorme. **Regla: VIF > 5 alarma, > 10 inadmisible.**

**En el TP:** el primer modelo dio **peso 83, IMC 78, altura 23** (todos por encima de 10); el resto ≈ 1.
**Remedio:** nos quedamos **solo con el IMC** (ya combina peso y altura, con sentido médico). En el modelo final todos
los VIF quedaron entre 1 y 1,4.

### ¿Cómo sé si el modelo es bueno? R², R² ajustado, test F y test t

- **R²:** qué porcentaje de la variación de la presión explica el modelo.
  $$R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2}$$
  $SS_{res}$ = lo que **no** explica; $SS_{tot}$ = toda la variación alrededor de la media. 0 = nada, 1 = todo.
- **R² ajustado:** el R² siempre sube al agregar variables, aunque sean basura. El ajustado **penaliza** cada variable extra:
  $$R^2_{aj} = 1 - (1 - R^2)\frac{n-1}{n-p-1}$$
  ($n$ = pacientes, $p$ = cantidad de variables).
- **Test F global:** $H_0$: **todos** los betas son 0 (ninguna variable ayuda). Si p chico → el modelo sirve para algo.
- **Test t de cada coeficiente:** $H_0$: $\beta_j = 0$ (esa variable no aporta, con las otras ya puestas).
  $$t_j = \frac{\hat\beta_j}{SE(\hat\beta_j)}$$
  $SE$ = error estándar: cuánto "bailaría" el coeficiente con otra muestra.

**En el TP:** **R² = 0,133** (explica 13%), R² ajustado 0,132 (casi igual: no hay variables basura), **F ≈ 1.047, p ≈ 0**.

### ¿13% no es muy poco?

Es **normal en salud**: la presión depende de muchísimas cosas que no tenemos (genética, sal, estrés, medicación,
el momento de la medición). Para **interpretar efectos** no hace falta un R² alto; para **predecir** a un paciente puntual sí.

### ¿Qué sube la presión? (resultados)

| Variable | Coeficiente | Qué significa (ceteris paribus) |
|---|---|---|
| edad | +0,42 | cada año suma ~0,4 mmHg (10 años → ~4 mmHg) |
| hombre | +3,3 | los hombres tienen ~3 mmHg más que mujeres iguales en lo demás |
| IMC | +0,75 | cada punto de IMC suma ~0,75 mmHg (de 25 a 30 → ~3,7 mmHg) |
| colesterol alto / muy alto | +4,3 / +6,3 | comparado con colesterol normal |
| glucosa alta / muy alta | +1,5 / −1,2 | vs normal (el negativo es raro: quizás los diabéticos tratados controlan más la presión; no se puede saber) |
| alcohol | +0,9 | chico pero significativo (p ≈ 0,001) |
| fuma | +0,3 | **no** significativo (p ≈ 0,16) |
| **activo** | **+0,1** | **no** significativo (**p ≈ 0,50**, IC de −0,19 a +0,39) |

### ¿Cuál fue la fórmula final de la regresión?

**La fórmula general (con símbolos):**
$$\widehat{\text{presión}} = \beta_0 + \beta_1\,\text{edad} + \beta_2\,\text{hombre} + \beta_3\,\text{IMC} + \beta_4\,\text{col}_2 + \beta_5\,\text{col}_3 + \beta_6\,\text{gluc}_2 + \beta_7\,\text{gluc}_3 + \beta_8\,\text{fuma} + \beta_9\,\text{alcohol} + \beta_{10}\,\text{activo}$$

**La fórmula con los números del TP** (los coeficientes son los mismos con o sin HC3; HC3 solo cambia los errores estándar):

$$\begin{aligned}
\widehat{\text{presión}} = {} & 81{,}32 + 0{,}42\,\text{edad} + 3{,}25\,\text{hombre} + 0{,}75\,\text{IMC} \\
& + 4{,}26\,\text{col}_2 + 6{,}31\,\text{col}_3 + 1{,}50\,\text{gluc}_2 - 1{,}22\,\text{gluc}_3 \\
& + 0{,}33\,\text{fuma} + 0{,}91\,\text{alcohol} + 0{,}10\,\text{activo}
\end{aligned}$$

| Término | Valor | Qué significa en criollo |
|---|---|---|
| intercepto $\beta_0$ | 81,32 | punto de partida (presión con todo en 0; no tiene sentido real, nadie tiene 0 años e IMC 0) |
| edad (años) | +0,42 | cada año suma 0,42 mmHg |
| hombre (1 = sí, 0 = no) | +3,25 | ser hombre suma 3,25 mmHg |
| IMC | +0,75 | cada punto de IMC suma 0,75 mmHg |
| col₂ (1 si colesterol alto) | +4,26 | colesterol alto suma 4,26 vs normal |
| col₃ (1 si muy alto) | +6,31 | colesterol muy alto suma 6,31 vs normal |
| gluc₂ / gluc₃ | +1,50 / −1,22 | glucosa alta / muy alta vs normal |
| fuma (0/1) | +0,33 | no significativo (p ≈ 0,18) |
| alcohol (0/1) | +0,91 | chico, significativo (p ≈ 0,003) |
| activo (0/1) | +0,10 | **no significativo** (p ≈ 0,50) |

Las variables 0/1 funcionan como "interruptores": si valen 1 suman su coeficiente, si valen 0 no suman nada.
Si el paciente tiene colesterol normal, col₂ y col₃ valen 0 los dos.

**Ejemplo 1:** hombre de 55 años, IMC 28, colesterol alto, glucosa normal, no fuma, no toma, activo.

| Término | Cuenta | Suma |
|---|---|---|
| intercepto | | 81,32 |
| edad | 0,42 × 55 | 22,95 |
| hombre | 3,25 × 1 | 3,25 |
| IMC | 0,75 × 28 | 20,90 |
| colesterol alto | 4,26 × 1 | 4,26 |
| activo | 0,10 × 1 | 0,10 |
| **presión predicha** | | **≈ 132,8 mmHg** |

**Ejemplo 2:** mujer de 45 años, IMC 23, todo normal, sedentaria:
81,32 + 0,42 × 45 + 0,75 × 23 = 81,32 + 18,78 + 17,17 ≈ **117,3 mmHg**.

(Las cuentas usan los coeficientes con todos sus decimales: 0,4173 y 0,7465.)

**Ojo:** es la presión **promedio** que el modelo espera para gente así. Una persona real puede estar bastante
arriba o abajo (el modelo explica solo el 13%: el resto es el error $\varepsilon$).

### ¿Cómo se lee el gráfico de coeficientes con IC 95%?

En el notebook, debajo de la fórmula, hay un gráfico con **una fila por variable**:

- El **punto** es el coeficiente (β): cuánto suma esa variable a la presión.
- La **rayita** horizontal es su **IC 95%** (con errores robustos HC3): el rango plausible del β verdadero.
- Hay una **línea vertical en el 0** ("no suma nada").

**La regla:** si la rayita **cruza el 0**, el efecto de esa variable **no se distingue de cero** (no es significativa).
Si queda **toda de un lado**, es significativa: a la derecha sube la presión, a la izquierda la baja.

**Qué se ve en el TP:**

- Colesterol, hombre, IMC y edad: rayitas bien a la derecha del 0 → **suben la presión**.
- **Activo (en rojo): la rayita cruza el 0** → el ejercicio **no** se asocia con la presión (p = 0,50).
- **Glucosa muy alta: queda a la izquierda** (negativa, −1,2). Es raro; lo más probable es que sea por **medicación**
  (los diabéticos suelen estar tratados y controlados también de la presión), pero con estos datos no lo podemos confirmar.

**Nota:** en el notebook la Fase 2A quedó más corta. Los chequeos de detalle (supuestos, outliers, Huber, Ridge/Lasso) se
pasaron al **Anexo A**, al final del notebook. Las conclusiones no cambian.

### ¿Por qué es tan importante que `active` dé p = 0,50?

Porque dice que, con edad, sexo, IMC, etc. fijos, **el ejercicio no se asocia con la presión**. Entonces, en estos datos,
el posible efecto del ejercicio sobre la enfermedad **no parece pasar por la presión** (la presión no actuaría como
mediador del ejercicio). Es un **insumo clave para el DAG** de la Fase 4.

### ¿Qué es Gauss-Markov y qué es BLUE?

El **teorema de Gauss-Markov** dice que, si se cumplen ciertos supuestos, MCO es **BLUE** (en castellano **MELI**):
*el mejor estimador lineal insesgado*.

- **Insesgado:** en promedio le pega al valor real (no se equivoca siempre para el mismo lado).
- **El mejor:** de todos los lineales insesgados, es el **más preciso** (menor varianza).

| Supuesto | En criollo | Test | Resultado en el TP |
|---|---|---|---|
| Linealidad | la relación es una recta | gráfico residuos vs predichos | OK (las "rayas" son por el redondeo de la presión) |
| **Homocedasticidad** | el tamaño del error es parecido para todos | **Breusch-Pagan** | **falla** → errores robustos HC3 |
| Normalidad de residuos | errores con forma de campana | **Jarque-Bera** + Q-Q | rechaza, pero aceptable (asimetría 0,9; N grande) |
| **Independencia** | el error de uno no "contagia" al siguiente | **Durbin-Watson** | **2,02 → OK** |
| No multicolinealidad | las X no repiten información | **VIF** | OK (1 a 1,4) |

**Ojo:** la normalidad **no** hace falta para que MCO sea BLUE; hace falta para que los tests t y F sean exactos.
Con N enorme, el TCL los salva igual.

### Breusch-Pagan y HC3: ¿qué es la heterocedasticidad?

- **Homocedasticidad:** el error es del mismo tamaño para todos. *Una balanza que se equivoca ±1 kg pese 50 o 100 kg.*
- **Heterocedasticidad:** el error cambia de tamaño. En el TP, el error es más grande en pacientes con presión predicha alta
  (el desvío de los residuos pasa de ~13 a ~18 mmHg): en el gráfico la nube "se abre" a la derecha.
- **Breusch-Pagan:** $H_0$: varianza constante. Hace una regresión de los **residuos al cuadrado** contra las X: si las X explican
  el tamaño del error, la varianza no es constante. Dio **p ≈ 10⁻²²² → hay heterocedasticidad**.
- **¿Qué rompe?** Los coeficientes siguen bien (insesgados), pero los **errores estándar y p-valores están mal calculados**.
- **Remedio: errores estándar robustos HC3**, que no suponen varianza constante. Dieron casi iguales y **ninguna conclusión cambió**.

**Frase para el oral:** *"Breusch-Pagan detectó heterocedasticidad; eso no sesga los coeficientes pero sí los errores estándar,
así que usé errores robustos HC3 y las conclusiones no cambiaron."*

### Jarque-Bera: ¿los residuos son normales?

$$JB = \frac{n}{6}\left(S^2 + \frac{(K-3)^2}{4}\right)$$
$S$ = asimetría y $K$ = curtosis de los residuos (una normal tiene $S = 0$ y $K = 3$). Si se alejan, JB crece.
Dio p ≈ 0 (rechaza), pero, como con Shapiro, con N gigante rechaza siempre. La asimetría (0,9) está en el rango
aceptable y hay **colas pesadas** (curtosis ≈ 5: algunas presiones muy altas). Con el TCL, **aceptable con advertencia**.

### Durbin-Watson: ¿los errores son independientes?

Mira si el residuo de un paciente se parece al del **siguiente** en la tabla.
$$DW = \frac{\sum_{i=2}^{n}(e_i - e_{i-1})^2}{\sum e_i^2}$$
Va de 0 a 4; **2 = sin autocorrelación**; regla: entre 1,5 y 2,5 está bien. Dio **2,02 → OK** (cada paciente es una persona distinta).

### Outlier, leverage y Cook: ¿qué diferencia hay?

| Concepto | Pregunta | Ejemplo | Regla | En el TP |
|---|---|---|---|---|
| **Outlier** (en Y) | ¿el modelo le erró muchísimo? | predijimos 120 y tiene 200 | residuo estudentizado $\lvert t_i\rvert > 3$ | ~760 |
| **Leverage** (palanca, en X) | ¿sus X son muy raras? | 64 años con IMC 55 | $h_{ii} > 2(p+1)/n$ | ~8.300 |
| **Influyente** | ¿si lo saco, cambian los coeficientes? | | **Cook** $> 4/n$ alerta, $> 0{,}5$ grave | ~4.500 alerta, **0 graves** (máx. 0,006) |

- **Residuo estudentizado:** el residuo en "cantidad de desvíos" (para comparar a todos en la misma escala).
- **Leverage:** qué tan lejos están las X de ese paciente del "paciente promedio".
- **Distancia de Cook:** combina error grande **y** X raras: cuánto se moverían **todos** los coeficientes si lo sacara.

**Qué hicimos:** son **casos reales** (presiones altas pero posibles), así que **no se borran "porque molestan"**.
Chequeamos sacando los influyentes y con una **regresión robusta de Huber** (les da menos peso a los extremos):
los coeficientes principales **cambian poco y no cambian de signo**; `active` sigue cerca de 0. **Conclusión robusta.**

### ¿Qué es Ridge? (desde cero)

**Ridge es una regresión lineal con una "multa" a los coeficientes (β) grandes.**

**¿Qué problema resuelve?** Cuando dos variables cuentan casi lo mismo (como **peso e IMC**), MCO no sabe a cuál
darle el crédito. Puede terminar con números locos, del tipo **peso +50 e IMC −48**, que se compensan entre sí.
La predicción sale bien, pero los β son **inestables**: con otra muestra podrían dar +30 y −28. Así no se pueden interpretar.

**La fórmula:**
$$\min_{\beta}\; \underbrace{\sum_{i=1}^{n} e_i^2}_{\text{errores al cuadrado}} \;+\; \underbrace{\lambda \sum_{j=1}^{p} \beta_j^2}_{\text{multa}}$$

- $\sum e_i^2$ = lo mismo que minimiza MCO: los errores al cuadrado.
- $\beta_j^2$ = cada coeficiente al cuadrado (un β de 50 "cuesta" 2.500; uno de 1 cuesta 1).
- $\sum_{j=1}^{p}$ = sumar sobre las $p$ variables (el intercepto no se multa).
- $\lambda$ (lambda) = **qué tan fuerte es la multa**. Lo elige la validación cruzada.
  - $\lambda = 0$ → no hay multa → es **MCO común**.
  - $\lambda$ grande → los β se achican mucho.

**Idea en criollo:** el modelo quiere errar poco, **pero** cada β grande le cuesta caro. Entonces, en vez de poner
+50 y −48, prefiere repartir algo como +2 y +1: casi el mismo error y mucho menos multa. Los β quedan **chicos y estables**.

**Ridge vs Lasso:**

- **Ridge** (multa con $\beta^2$) **achica** los β pero **nunca los hace 0**: todas las variables quedan.
- **Lasso** (multa con $\lvert\beta\rvert$) puede llevar β **exactamente a 0**: **saca variables** del modelo.

**En el TP no hizo falta:** el problema era peso/altura/IMC juntos, y lo resolvimos **quedándonos solo con el IMC**
(VIF < 5). Igual lo probamos sobre el modelo con las tres y dio casi lo mismo que MCO, porque con 68.586 pacientes
hay datos de sobra para estimar bien.

**Frase para el oral:** *"Ridge es una regresión que multa los coeficientes grandes con lambda por la suma de los β al
cuadrado; sirve cuando hay multicolinealidad para que los coeficientes no se disparen. Con lambda igual a cero es MCO.
En mi TP no hizo falta porque saqué peso y altura y dejé solo el IMC."*

### Ridge y Lasso: ¿hacían falta?

La **regularización** agrega una **"multa" por tener coeficientes grandes**, para estabilizarlos:

- **Ridge (L2):** $\min \sum e_i^2 + \lambda \sum \beta_j^2$ → achica los coeficientes, **nunca los hace 0**. "Reparte" entre variables correlacionadas.
- **Lasso (L1):** $\min \sum e_i^2 + \lambda \sum \lvert\beta_j\rvert$ → puede **anular** coeficientes (elige variables).
- **ElasticNet:** mezcla de los dos.
- $\lambda$ (lambda) = tamaño de la multa (0 = MCO normal). Se elige por **validación cruzada**. Antes hay que **estandarizar** las X.

**En el TP:** probados sobre el modelo con peso, altura e IMC juntos, dieron **casi lo mismo que MCO** (solo "repartieron" un poco
entre las tres colineales) y Lasso no anuló ninguna. Con 68.586 pacientes y 12 variables **hay datos de sobra**: la regularización
sirve sobre todo con **pocas filas o muchas variables**. **Decisión:** MCO con solo IMC y errores HC3.

### Conclusión de la Fase 2, Parte A

1. El modelo explica ~13% de la presión (bajo pero normal en salud); el test F confirma que sirve.
2. Lo que más sube la presión: **colesterol alto/muy alto (+4 a +6), ser hombre (+3), IMC (+0,75 por punto), edad (+0,4 por año)**.
3. **La actividad física no se asocia con la presión** (p ≈ 0,50): insumo para el DAG.
4. Heterocedasticidad resuelta con HC3; colas pesadas aceptables; independencia y VIF OK; sin influyentes graves.

**En una frase:** *"La presión sube con colesterol, sexo masculino, IMC y edad; el ejercicio no la mueve una vez que controlo lo demás,
así que en estos datos el efecto del ejercicio sobre la enfermedad no parece pasar por la presión."*

# 11. Fase 2 (Parte B): PCA

### ¿Qué es el PCA?

**PCA = Análisis de Componentes Principales.** Sirve para **resumir muchas variables que se pisan entre sí en pocas variables nuevas**.

Tenemos 6 variables numéricas: edad, altura, peso, IMC, presión alta y presión baja. Varias cuentan casi lo mismo
(peso con IMC, presión alta con baja). El PCA arma **variables nuevas**, los **componentes principales (PC)**, que
**no se pisan entre sí** y guardan la mayor parte de la información.

*Ejemplo cotidiano:* para describir a una persona podés decir altura, largo de piernas, largo de brazos, talle de zapatillas...
pero casi todo eso se resume en **"qué tan grande es"**. Ese "qué tan grande es" sería un componente principal.

**Cada PC es una mezcla de las variables originales:**
$$PC_k = w_{1k}\,x_1 + w_{2k}\,x_2 + \dots + w_{6k}\,x_6$$

- $x_1, \dots, x_6$ = las variables originales (estandarizadas).
- $w$ = los **loadings** (pesos): cuánto aporta cada variable a ese componente. Si un loading es grande, esa variable
  "manda" en el componente.
- **PC1** es la dirección en la que los datos **varían más**; **PC2** la siguiente (sin pisarse con PC1); y así.
- **Autovalor** $\lambda_k$ (lambda) = cuánta información (varianza) captura el componente $k$, medida en "variables":
  $\lambda = 1$ equivale a una variable original. (Ojo: no es el mismo λ de Ridge.)

### ¿Por qué hay que estandarizar antes?

Estandarizar es **restar la media y dividir por el desvío** de cada variable, para que todas queden en la misma escala.
Si no, la variable con números más grandes (la presión, en 120) "domina" sobre otra con números chicos (el IMC, en 27),
solo por la unidad de medida y no por su importancia.

### ¿Por qué se ajusta solo con Train?

Partimos los datos en **Train (80%)** y **Test (20%)**. El escalado y el PCA se **aprenden solo con Train** y después se
**aplican** a Test. Si usáramos Test para aprender, estaríamos **"espiando"** los datos de prueba (se llama *data leakage*,
fuga de información) y los resultados quedarían inflados.

### ¿Cuántos componentes me quedo?

| PC | Autovalor λ | % de la información | % acumulado |
|---|---|---|---|
| PC1 | 2,37 | 39,5% | 39,5% |
| PC2 | 1,33 | 22,1% | 61,6% |
| PC3 | 1,16 | 19,3% | **80,9%** |
| PC4 | 0,88 | 14,6% | 95,5% |
| PC5 | 0,26 | 4,4% | 99,9% |
| PC6 | 0,01 | 0,1% | 100% |

Reglas de la cátedra:

- **Kaiser:** quedarse con los que tienen **λ > 1** (aportan más que una variable original) → **3**.
- **Varianza acumulada entre 70% y 90%** → con 3 llegamos a **81%**.
- **Codo** del gráfico (*scree plot*): acá no es muy claro.

**Decisión: 3 componentes** en lugar de 6 variables, guardando el 81% de la información.

### ¿Qué significa cada componente?

Se interpreta mirando los **loadings** (qué variables pesan más):

| Variable | PC1 | PC2 |
|---|---|---|
| edad | 0,18 | −0,35 |
| altura | 0,05 | 0,24 |
| peso | **0,52** | **0,51** |
| IMC | **0,51** | **0,40** |
| presión alta | **0,48** | **−0,44** |
| presión baja | **0,46** | **−0,44** |

- **PC1 (~40%) = "carga cardiometabólica":** todos positivos, sobre todo peso, IMC y presiones. PC1 alto = persona
  **más pesada y con presión más alta**.
- **PC2 (~22%) = "cuerpo vs presión":** peso/IMC con signo **+**, presión y edad con signo **−**. Separa a los que son
  grandes pero con presión normal de los que tienen presión alta sin tanto peso.
- **PC3 (~19%) = casi solo la altura.**

### ¿Los componentes separan a enfermos de sanos?

En Test (datos que el PCA nunca vio):

| | PC1 promedio | PC2 promedio |
|---|---|---|
| sanos | −0,57 | +0,24 |
| enfermos | **+0,60** | −0,27 |

- Los **enfermos tienen PC1 más alto**: más "carga cardiometabólica" → se asocia con la enfermedad.
- Tienen PC2 más bajo: están más del lado de la **presión** que del peso.
- **Pero en el gráfico las nubes de enfermos y sanos se superponen mucho:** estas 6 variables solas **no alcanzan para
  separar** enfermos de sanos. Eso es trabajo de los modelos de la Fase 3.

**Frase para el oral:** *"El PCA resumió 6 variables continuas en 3 componentes que explican el 81% de la varianza, por Kaiser
y varianza acumulada. PC1 es una carga cardiometabólica, peso y presión, y es mayor en los enfermos. Estandarizamos y ajustamos
solo en Train para no filtrar información de Test."*

### Conclusión de toda la Fase 2

1. **Regresión:** la presión sube con colesterol, sexo masculino, IMC y edad; **el ejercicio no se asocia con la presión**
   (p ≈ 0,5), así que en el DAG la presión probablemente **no** sea un mediador del ejercicio.
2. **PCA:** 6 variables se resumen en 3 componentes (81%). PC1 = carga cardiometabólica, más alta en enfermos.
3. Para la Fase 3 ya quedó hecho el **split 80/20** (Train/Test), estratificado por `cardio` (misma proporción de enfermos en los dos).

# 12. Fase 3: Torneo de modelos para predecir `cardio`

### ¿Qué cambia en la Fase 3?

Cambia la pregunta. Ya no es "¿qué efecto tiene cada variable?", sino **"dado un paciente, ¿qué tan probable es que
esté enfermo?"**. Es **predecir**. Comparamos 4 modelos (logística, Naive Bayes, árbol y Random Forest) con reglas justas,
como un torneo.

Variables usadas: edad, sexo, IMC, presión alta y baja, colesterol y glucosa (dummies), fuma, alcohol y `active`.

### ¿Cuáles son las reglas del torneo? (Train, validación cruzada y Test)

Pensalo como estudiar para un examen:

- **Train (80%, 54.868 pacientes) = los ejercicios para practicar.** Con esto se entrena cada modelo y se eligen sus
  "perillas" (hiperparámetros).
- **Validación cruzada = los simulacros.** Train se parte en 5 pedazos: se entrena con 4 y se prueba con el 5º, rotando
  5 veces. Así comparo modelos **sin tocar Test**. Es "estratificada": cada pedazo mantiene el 50/50 de enfermos.
- **Test (20%, 13.718 pacientes) = el examen final.** Se usa **una sola vez, al final**. Si lo uso para ajustar, es como
  ver el examen antes de rendirlo: la nota sale inflada (trampa).

### Regresión logística: ¿qué es?

Es como la regresión lineal, pero para una Y de **0/1** (sano/enfermo). En vez de predecir Y directo, predice una
**probabilidad** usando la curva **sigmoide**, una "S" que **siempre da entre 0 y 1**:

$$P(\text{cardio}=1) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x_1 + \dots)}}$$

- $e$ = el número 2,718... (la base de los logaritmos naturales).
- $\beta_0 + \beta_1 x_1 + \dots$ = la misma "fórmula de recta" de siempre; la sigmoide la "aplasta" para que quede entre 0 y 1.
- Equivale a decir: $\log\frac{p}{1-p} = \beta_0 + \beta_1 x_1 + \dots$ (el **logit**: log de los odds).
- **Odds** $= \frac{p}{1-p}$: las "chances". Si p = 0,75, los odds son 3 a 1.
- Los β se estiman por **máxima verosimilitud**: los β que hacen **más probables** los datos que observamos.

**Odds ratio (OR) $= e^{\beta}$:** por cuánto **se multiplican las chances** de estar enfermo cuando la variable sube 1,
ceteris paribus. **OR > 1 sube el riesgo; OR < 1 lo baja; OR = 1 no hace nada.**

| Variable | OR | Qué significa |
|---|---|---|
| colesterol muy alto | **2,94** | casi **triplica** las chances vs normal |
| colesterol alto | 1,45 | +45% de chances |
| presión alta | 1,06 por mmHg | 10 mmHg más → $1{,}06^{10} \approx 1{,}75$: chances ×1,75 |
| edad | 1,05 por año | cada año +5% de chances |
| **activo** | **0,79** (IC 0,75 a 0,83) | los activos tienen **~21% menos chances**, con lo demás fijo |

**Ojo:** el OR de `active` es una **asociación ajustada**, todavía no un efecto causal (eso es la Fase 4).

### Naive Bayes: ¿qué es y por qué hay que calibrarlo?

Usa el **teorema de Bayes**: para cada paciente calcula qué clase (sano o enfermo) es más probable dado lo que ve, y elige
la más probable (**MAP**, máximo a posteriori):
$$P(\text{clase} \mid x) \propto P(\text{clase}) \prod_j P(x_j \mid \text{clase})$$

- $P(\text{clase})$ = qué tan común es la clase (acá 50/50).
- $\prod_j$ = multiplicar sobre todas las variables; $P(x_j \mid \text{clase})$ = qué tan típico es ese valor en esa clase.
- $\propto$ = "proporcional a".

Es **"ingenuo"** porque supone que las variables son **independientes entre sí** (acá es falso: presión alta y baja van juntas).
Por eso "cuenta dos veces" la misma información y sus probabilidades salen **sobreconfiadas** (pegadas a 0 o 1).

**Calibrar** = corregir las probabilidades para que sean creíbles: si el modelo dice "70%", que de verdad el 70% de esos pacientes
esté enfermo. Se mide con el **Brier** (ver métricas). Naive Bayes calibrado bajó el Brier de **0,23 a 0,20** sin cambiar el AUC:
**calibrar arregla las probabilidades, no el orden** de quién es más riesgoso.

### Árbol de decisión: ¿qué es el overfitting y la poda?

Un árbol hace **preguntas de sí/no** ("¿presión alta > 129?") y va partiendo a los pacientes buscando grupos lo más "puros"
posible (todos sanos o todos enfermos). La pureza se mide con **Gini**: $1 - \sum_k p_k^2$ ($p_k$ = proporción de cada clase en
el grupo; 0 = grupo puro).

- **Sin podar:** el árbol creció hasta **15.263 hojas**, acertó el **100% en Train**... y en validación cruzada su AUC cayó a **0,64**.
  **Memorizó** en vez de aprender: eso es **overfitting** (sobreajuste). *Como el alumno que memoriza las respuestas del
  práctico y en el examen, con preguntas nuevas, no sabe nada.*
- **Poda por costo-complejidad:** $R_\alpha(T) = R(T) + \alpha\,|T|$ = error del árbol + una multa $\alpha$ por cada hoja ($|T|$ = cantidad de hojas).
  Con $\alpha$ elegido por validación cruzada quedó con **7 hojas** y el AUC **subió a 0,78**.
- La **primera pregunta del árbol** (nodo raíz) es sobre la **presión alta**: es la variable que mejor separa enfermos de sanos.

### Random Forest: ¿qué es?

Un **bosque** de muchos árboles (200). Cada árbol:

- se entrena con una **muestra bootstrap** (sorteo con reposición) de Train, y
- en cada corte mira solo **algunas variables** al azar.

Así cada árbol se equivoca **distinto**, y al **promediarlos los errores se cancelan** (*bagging* + decorrelación).
*Como preguntarle a 200 médicos distintos y quedarte con el promedio, en vez de confiar en uno solo.*

- **OOB (out-of-bag):** cada árbol deja afuera ~37% de los pacientes en su sorteo; evaluarlo con ellos da una validación
  "gratis" (acierto OOB = 0,74).
- Hiperparámetros elegidos con `RandomizedSearchCV` (prueba combinaciones al azar con validación cruzada):
  profundidad máxima 10, mínimo 5 pacientes por hoja, 50% de las variables por corte.

### ¿Qué mide cada métrica?

| Métrica | Qué mide, en criollo | Mejor si |
|---|---|---|
| **Accuracy** | % de aciertos | alto |
| **Precision** | de los que marqué enfermos, cuántos lo son | alto |
| **Recall** | de los enfermos de verdad, cuántos detecté | alto |
| **F1** | equilibrio entre precision y recall (macro: promedia las 2 clases por igual; weighted: pondera por tamaño) | alto |
| **ROC-AUC** | probabilidad de que el modelo le dé más riesgo a un enfermo que a un sano elegidos al azar (0,5 = tirar una moneda; 1 = perfecto) | alto |
| **PR-AUC** | como ROC-AUC, pero enfocada en detectar enfermos | alto |
| **Brier** | error de las probabilidades: $\frac{1}{n}\sum (p_i - y_i)^2$ ($p_i$ = probabilidad que dio el modelo; $y_i$ = 0 o 1 real) | **bajo** |
| **Calibración** | si dice "70%", ¿el 70% está enfermo? (gráfico: un modelo calibrado sigue la diagonal) | sobre la diagonal |

### ¿Quién ganó el torneo?

| Modelo (en Test) | Accuracy | ROC-AUC | Brier |
|---|---|---|---|
| **Random Forest** | 0,730 | **0,798** | **0,182** |
| Logística | 0,726 | 0,792 | 0,187 |
| Árbol podado | 0,724 | 0,775 | 0,188 |
| Naive Bayes calibrado | 0,705 | 0,766 | 0,196 |
| Naive Bayes | 0,693 | 0,766 | 0,234 |

- **Gana Random Forest (AUC ≈ 0,80)**, pero la **logística queda muy cerca (≈ 0,79)** y es mucho más fácil de explicar.
- Naive Bayes es el peor y el menos calibrado.
- **Ningún modelo pasa de ~0,80:** con estas variables hay un **techo** (falta información clínica).
- En validación cruzada (anexo A.6) los resultados son **estables**: desvíos de ~0,003 entre pliegues.

### ¿Qué es el umbral por costos?

El modelo da una probabilidad; hay que decidir **a partir de cuánto** decimos "enfermo". Por defecto es **0,5**, pero eso supone
que **los dos errores cuestan lo mismo**. En salud:

- **Falso negativo** (enfermo que no detecto) → es **grave**.
- **Falso positivo** (falsa alarma) → molesto, pero menos grave.

Suponemos que un falso negativo cuesta **3 veces** más:
$$\text{umbral} = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{1+3} = 0{,}25$$
($C_{FP}$ = costo de una falsa alarma; $C_{FN}$ = costo de un enfermo no detectado). Con los datos (OOB de Train) dio **0,26**.

| Umbral (en Test) | Enfermos no detectados | Falsas alarmas | Recall | Costo total |
|---|---|---|---|---|
| 0,50 | 2.117 | 1.582 | 0,69 | 7.933 |
| **0,26** | **581** | 4.274 | **0,91** | **6.017** |

Con umbral 0,26 se detecta el **91%** de los enfermos (en vez del 69%), a cambio de más falsas alarmas, y el **costo total baja**.
**El umbral es una decisión clínica, no estadística.**

### ¿Qué variables usa el modelo? Importancia por permutación vs MDI

- **MDI** (la que trae el Random Forest): cuánto mejoran la pureza (Gini) los cortes con cada variable, en Train.
  Está **sesgada** a favor de variables continuas con muchos valores distintos.
- **Permutación** (la confiable): en **Test**, se **mezcla al azar** una columna y se mide cuánto cae el AUC. Si el modelo
  empeora mucho, esa variable importaba. *Es como sacarle una pieza al motor y ver si sigue andando.*

| Variable | MDI (Train) | Permutación (Test) |
|---|---|---|
| presión alta | 0,51 | **0,185** |
| edad | 0,16 | 0,037 |
| colesterol muy alto | 0,07 | 0,031 |
| IMC | 0,07 | 0,006 |
| presión baja | 0,16 | 0,004 |
| activo | 0,01 | 0,002 |

- Lo que más usa el modelo: **presión alta** (por lejos), **edad** y **colesterol muy alto**.
- **Presión baja** parece importante por MDI (0,16) pero casi nada por permutación (0,004): es el **sesgo de MDI** y además
  repite la información de la presión alta. Mejor confiar en permutación.
- **`active` es de las menos importantes para predecir.**

### ¿Si `active` casi no sirve para predecir, quiere decir que el ejercicio no tiene efecto?

**No. Predecir ≠ causar.** Que la presión sea la mejor para **predecir** no la convierte en la **palanca** que conviene mover.
Una variable importante puede ser un **confusor**, un **reflejo** (proxy) de otra cosa, o incluso una **consecuencia** de la
enfermedad. Y una variable que predice poco (como `active`) puede tener un **efecto causal real pero chico**.
Para saber **qué pasa si intervenimos** (si hacemos que alguien sea activo: $do(\text{active}=1)$) hace falta la **Fase 4**.

**Frase para el oral:** *"El Random Forest fue el mejor (AUC 0,80), apenas por encima de la logística (0,79), que es más
interpretable. La presión alta es la variable más importante para predecir, pero importancia predictiva no es efecto causal:
eso lo responde la Fase 4."*

### Conclusión de la Fase 3

1. **Ganó Random Forest (AUC 0,80)**; la logística quedó muy cerca (0,79) y se explica mejor. Hay un techo de ~0,80.
2. En la logística, **activo tiene OR = 0,79**: ~21% menos chances de enfermedad, ajustando por lo demás (asociación, no causa).
3. El **árbol sin podar sobreajusta** (100% en Train, 0,64 en CV); podado (7 hojas) mejora a 0,78.
4. **Calibrar** arregla las probabilidades (Brier de Naive Bayes 0,23 → 0,20).
5. Con costos 3 a 1, el **umbral óptimo es 0,26**: detecta el 91% de los enfermos.
6. Lo que más predice: **presión alta, edad, colesterol muy alto**. `active` predice poco, pero **predecir ≠ causar**.

# 13. Glosario de símbolos

| Símbolo | Se lee | Qué es |
|---|---|---|
| $\mu$ | mu | media de la **población** (desconocida) |
| $\bar{x}$ | x barra | media de la **muestra** |
| $\sigma$ | sigma | desvío estándar de la población |
| $s$ | ese | desvío estándar de la muestra |
| $s^2$ | ese cuadrado | varianza de la muestra |
| $n$, $N$ | ene | tamaño de un grupo / total |
| $p$, $\hat p$ | p, p sombrero | proporción (el sombrero indica "calculada en la muestra") |
| $\alpha$ | alfa | nivel de significación (0,05) |
| $\beta$ | beta | prob. de error tipo II; en regresión, un coeficiente |
| $H_0$, $H_1$ | hache cero, hache uno | hipótesis nula y alternativa |
| $\sum$ | sumatoria | "sumar todos" |
| $\chi^2$ | ji cuadrado | estadístico del test de independencia |
| $F$ | efe | estadístico del ANOVA |
| $d$ | d de Cohen | tamaño de efecto para 2 medias |
| $V$ | V de Cramér | tamaño de efecto para categóricas |
| $\eta^2$ | eta cuadrado | tamaño de efecto del ANOVA |
| $SS$, $MS$ | | suma de cuadrados, cuadrado medio |
| $e^{\beta}$ | e a la beta | odds ratio en regresión logística |
| IC | | intervalo de confianza |
| $\varepsilon$ | épsilon | error de la regresión (lo que el modelo no explica) |
| $\hat y$ | y sombrero | valor predicho por el modelo |
| $e_i$ | | residuo: real menos predicho |
| $R^2$ | erre cuadrado | % de la variación de Y que explica el modelo |
| $\lambda$ | lambda | tamaño de la "multa" en Ridge/Lasso |
| VIF | | factor de inflación de la varianza (multicolinealidad) |
| $h_{ii}$ | | leverage (palanca) de un paciente |
| PC | | componente principal (variable nueva del PCA) |
| $w$ | | loading: peso de cada variable en un componente |
| OR | odds ratio | $e^{\beta}$: por cuánto se multiplican las chances |
| $\alpha$ (en árboles) | alfa | multa por cada hoja en la poda (no confundir con el nivel de significación) |
| AUC | | área bajo la curva ROC (0,5 = azar, 1 = perfecto) |
| $C_{FP}$, $C_{FN}$ | | costo de una falsa alarma / de un enfermo no detectado |
| $do(\cdot)$ | operador do | "intervenir": forzar el valor de una variable |

# 14. Preguntas para el oral

Intentá contestarlas en voz alta antes de mirar la respuesta corta.

1. **¿Cuál es la pregunta de tu TP?** ¿Hacer actividad física (T = `active`) reduce la enfermedad cardiovascular (Y = `cardio`), controlando por confusores?
2. **¿Qué pasa si al final el ejercicio no tiene efecto?** El TP no pierde sentido: se evalúa el método. Si el efecto desaparece al controlar, la diferencia cruda era confusión (gran conclusión); si no hay efecto, se discute la limitación de `active` (sí/no autodeclarado).
3. **¿Qué es un confusor? Dame un ejemplo de tu TP.** Una variable que causa T y Y a la vez. La edad: los mayores hacen menos ejercicio y se enferman más.
4. **¿Por qué no alcanza con comparar % de enfermos entre activos y sedentarios?** Porque mide asociación; la diferencia puede venir de confusores.
5. **¿Diferencia entre confusor y mediador?** El confusor está antes de T (se ajusta); el mediador está entre T e Y (no se ajusta si quiero el efecto total).
6. **¿Cuántos datos tenías y qué limpiaste?** 70.000; saqué 24 duplicados y 1.390 imposibles; quedaron 68.586.
7. **¿Los errores eran MCAR?** No: 75% de enfermos entre descartadas vs 50%. Probablemente MAR. Los borré igual (2%, `active` balanceada) y lo declaré como limitación.
8. **¿Qué limitación tiene `active`?** Autodeclarada, binaria, sin intensidad; posible causalidad inversa.
9. **¿Un test necesita dos variables?** Casi siempre: una categórica que arma los grupos y otra que se mide; el tipo de cada una decide el test. Excepción: t de una muestra (una variable contra un valor fijo).
10. **¿Y si una variable es simétrica y la otra no?** La asimetría solo importa en las numéricas; si alguna numérica está torcida, uso la versión no paramétrica (Mann-Whitney, Kruskal-Wallis, Spearman). Dos categóricas: chi² siempre.
11. **¿Por qué chi² y no ANOVA para `active` vs colesterol, si tiene 3 clases?** Porque el test lo decide el tipo de variables: ANOVA necesita una numérica para promediar; acá las dos son categóricas, se cuentan en una tabla 2×3 → chi² con gl = 2.
12. **¿Qué es el p-valor?** La probabilidad de ver datos así o más extremos si $H_0$ fuera cierta. No es la probabilidad de que $H_0$ sea cierta.
13. **¿Por qué no usaste Shapiro-Wilk?** Con N enorme rechaza por diferencias insignificantes; triangulé con asimetría, curtosis y Q-Q, y me apoyé en el TCL.
14. **¿Por qué Welch y no Student?** Welch no supone varianzas iguales y funciona bien en los dos casos.
15. **¿Por qué Mann-Whitney para el IMC?** Asimetría 1,35, fuera de [−1, 1]; usa rangos y no le afectan los outliers.
16. **¿Cómo elegiste entre t de Welch y Mann-Whitney?** Por la asimetría: entre −1 y 1 Welch (edad, altura); fuera Mann-Whitney (IMC); en el límite los dos (peso), y como coincidieron la conclusión es robusta.
17. **¿Qué test usaste para `active` vs `cardio` y por qué?** Chi-cuadrado, porque las dos son categóricas.
18. **¿Qué dio?** 48,5% vs 53,3%, −4,7 puntos, IC [−5,7; −3,8], p ≈ 10⁻²³, V = 0,04: asociación real pero débil.
19. **¿Cómo se calculan los esperados del chi² y qué son los gl?** E = total fila × total columna / total (lo que habría si no hubiera relación: 49,5% de enfermos en cada grupo); gl = (filas−1)(columnas−1) = 1.
20. **¿Cómo interpretás el IC 95% [−5,7; −3,8]?** Es el rango plausible de la diferencia verdadera en la población; si repitiera el estudio 100 veces, ~95 intervalos atraparían el valor real. Como no incluye el 0, los activos tienen al menos 3,8 puntos menos de enfermos. Equivale a p < 0,05, pero además da el tamaño.
21. **Si casi todo dio significativo en la ronda A, ¿esas variables influyen o no?** Significativo = la diferencia existe, no que sea grande. Con N enorme se detecta todo (0,2 años de edad); los tamaños de efecto minúsculos dicen que influyen muy poco.
22. **Si p es tan chico, ¿por qué decís que el efecto es chico?** Porque con N grande todo da significativo; el tamaño de efecto (V = 0,04) es lo que mide la magnitud.
23. **¿Qué es un ANOVA?** Un test de hipótesis que compara las medias de 3 o más grupos; $F$ = variación entre grupos / variación dentro de los grupos.
24. **¿Tu ANOVA prueba que la edad causa colesterol alto?** No: solo muestra que la edad media difiere entre grupos de colesterol. La dirección causal la pone el conocimiento del tema. Lo usé para ver cómo se conectan los confusores (para el DAG).
25. **¿Por qué ANOVA y no varios t-tests?** Por la inflación de alfa: con 3 comparaciones el riesgo de falso positivo sube a ~14%.
26. **¿Qué ANOVA usaste y por qué?** ANOVA de Welch + Games-Howell, porque los residuos eran aceptablemente normales pero Levene rechazó varianzas iguales.
27. **¿Qué es η² y cuánto dio?** Fracción de la variabilidad explicada por el grupo: 0,026 (chico).
28. **¿Qué es un post-hoc?** Compara los pares después del ANOVA corrigiendo la inflación de alfa (Tukey, Games-Howell, Bonferroni).
29. **¿Contra qué variable testeaste los posibles confusores?** Contra las dos: ronda A contra `active` (los grupos son casi iguales) y ronda B contra `cardio` (edad, peso/IMC y colesterol pesan fuerte). Un confusor tiene que pasar las dos.
30. **¿Todas las variables son confusoras?** No: ninguna es fuerte porque los grupos son casi iguales. Seguros: edad y sexo. Candidatos débiles: fuma y alcohol. Dudosos (posibles mediadores): peso/IMC, colesterol, glucosa. Altura: irrelevante.
31. **¿Quiénes son tus confusores?** Seguros: edad y sexo. Dudosos (posibles mediadores): colesterol, glucosa, peso/IMC. Se decide con el DAG.
32. **¿Por qué incluís el sexo si no dio significativo?** Porque los confusores se eligen por teoría, no solo por p-valores.
33. **¿Cómo se controla un confusor?** Estratificando, con regresión logística (OR = $e^{\beta_1}$) o con propensity score / matching.
34. **¿Qué es un odds ratio?** Cuántas veces se multiplican los odds de enfermarse por ser activo; < 1 protege, 1 no hay efecto.
35. **¿Por qué fumar parece proteger?** Datos autodeclarados / causalidad inversa / confusores (los fumadores son más hombres y jóvenes). Asociación ≠ causalidad.
36. **¿Qué es una regresión lineal y cómo se estiman los betas?** Una fórmula de recta que explica un número con otros; MCO elige los betas que minimizan la suma de errores al cuadrado.
37. **¿Cuál fue la fórmula final?** Presión = 81,32 + 0,42·edad + 3,25·hombre + 0,75·IMC + 4,26·col alto + 6,31·col muy alto + 1,50·gluc alta − 1,22·gluc muy alta + 0,33·fuma + 0,91·alcohol + 0,10·activo. Ej.: hombre de 55, IMC 28, colesterol alto, activo → ≈ 133 mmHg.
38. **¿Qué significa ceteris paribus?** Cada coeficiente se lee con las demás variables fijas: edad +0,42 = un año más, mismo sexo, IMC, etc., suma 0,42 mmHg.
39. **¿Por qué la presión y no `cardio` como Y?** La regresión lineal necesita Y continua; `cardio` es 0/1 (va con logística en Fase 3).
40. **¿Qué es una dummy y qué es la categoría de referencia?** Una variable 0/1 por cada categoría menos una; los coeficientes se comparan contra la que queda (colesterol normal).
41. **¿Qué es la multicolinealidad y cómo la resolviste?** Variables que repiten información; VIF de peso 83, IMC 78, altura 23; me quedé solo con el IMC.
42. **El R² es 13%, ¿el modelo es malo?** No para interpretar: en salud es normal; sirve para estimar efectos, no para predecir a una persona.
43. **¿Qué diferencia hay entre R² y R² ajustado?** El ajustado penaliza las variables extra; dieron casi iguales (0,133 y 0,132).
44. **¿Qué te dice el coeficiente de `active`?** +0,1 con p = 0,50: con lo demás fijo, el ejercicio no se asocia con la presión; el efecto sobre la enfermedad no parece pasar por la presión.
45. **¿Qué es Gauss-Markov / BLUE?** Si se cumplen los supuestos, MCO es el mejor estimador lineal insesgado (el más preciso entre los que en promedio aciertan).
46. **¿Qué encontraste con Breusch-Pagan y qué hiciste?** Heterocedasticidad (p ≈ 0); no sesga los betas pero sí los errores estándar; usé errores robustos HC3 y nada cambió.
47. **¿Para qué sirve Durbin-Watson y cuánto dio?** Chequea independencia de los errores; 2,02 (entre 1,5 y 2,5) → OK.
48. **Diferencia entre outlier, leverage e influyente.** Outlier: el modelo le erra mucho (Y); leverage: X raras; influyente (Cook): si lo saco cambian los coeficientes. Ninguno grave (Cook máx. 0,006).
49. **¿Qué es Ridge?** Una regresión que suma una multa λ·Σβ² para que los coeficientes no se disparen con multicolinealidad; con λ = 0 es MCO; a diferencia de Lasso, nunca lleva un β a 0.
50. **¿Usaste Ridge o Lasso?** Los probé: dieron casi igual que MCO porque hay datos de sobra; me quedé con MCO con solo IMC y HC3.
51. **¿Cómo se lee el gráfico de coeficientes?** Punto = β, rayita = IC 95% (HC3); si cruza el 0 no es significativo. `active` (en rojo) cruza el 0.
52. **¿Qué es el PCA?** Resume variables que se pisan en pocas variables nuevas (componentes) que no se pisan entre sí; cada una es una mezcla con pesos (loadings).
53. **¿Por qué estandarizar antes del PCA?** Para que ninguna variable domine solo por su unidad (presión en 120 vs IMC en 27).
54. **¿Por qué ajustar el PCA solo en Train?** Para no espiar los datos de Test (data leakage).
55. **¿Cuántos componentes elegiste y por qué?** 3: tienen autovalor > 1 (Kaiser) y suman 81% de la varianza (entre 70 y 90%).
56. **¿Qué es PC1?** Carga cardiometabólica (peso, IMC y presiones, 40%); es mayor en los enfermos (+0,6 vs −0,57).
57. **¿El PCA separa enfermos de sanos?** Solo en parte: las nubes se superponen mucho; separar es trabajo de los modelos de la Fase 3.
58. **¿Cómo organizaste el torneo de modelos?** Train 80% para entrenar y elegir hiperparámetros, validación cruzada de 5 pliegues estratificada para comparar, y Test 20% una sola vez al final, como examen.
59. **¿Por qué no se puede usar Test para ajustar?** Porque sería ver el examen antes: el resultado queda optimista (inflado).
60. **¿Qué es la regresión logística?** Una regresión para Y de 0/1 que da una probabilidad con la sigmoide; los β se leen como OR = e^β.
61. **¿Qué OR dio `active` y qué significa?** 0,79 (IC 0,75 a 0,83): los activos tienen ~21% menos chances, con lo demás fijo. Es asociación ajustada, no causa.
62. **¿Por qué Naive Bayes es "ingenuo" y por qué se calibra?** Supone variables independientes (falso: presión alta y baja van juntas), así que da probabilidades sobreconfiadas; calibrar las corrige (Brier 0,23 → 0,20).
63. **¿Qué es el overfitting? Dame el ejemplo del TP.** Memorizar Train: el árbol sin podar tuvo 15.263 hojas, 100% en Train y AUC 0,64 en CV; podado (7 hojas) subió a 0,78.
64. **¿Qué es un Random Forest?** Muchos árboles con muestras bootstrap y variables al azar; se promedian y los errores se cancelan.
65. **¿Qué es el ROC-AUC?** La probabilidad de que el modelo le dé más riesgo a un enfermo que a un sano al azar; 0,5 = moneda, 1 = perfecto.
66. **¿Qué mide el Brier?** El error de las probabilidades (promedio de (p − y)²); más chico es mejor.
67. **¿Quién ganó y por qué no elegirías siempre el ganador?** Random Forest (0,80), pero la logística (0,79) casi empata y es mucho más interpretable.
68. **¿Qué es el umbral por costos y cuánto dio?** Si un falso negativo cuesta 3 veces más, umbral = 1/(1+3) = 0,25; con datos 0,26, detecta el 91% de los enfermos y baja el costo total.
69. **¿Por qué permutación y no MDI?** MDI está sesgada a variables continuas (presión baja parecía importante y no lo es); permutación mide en Test cuánto cae el AUC al mezclar la variable.
70. **Si `active` predice poco, ¿el ejercicio no sirve?** No: predecir ≠ causar. Una variable puede predecir poco y tener efecto causal; eso se ve en la Fase 4.

# 15. Lo que falta (se completa a medida que avanzamos)

- **Fase 4:** DAG, DoWhy, refutaciones, E-value, Double ML.
- **Fase 5 y 6:** bitácora, app y defensa.
