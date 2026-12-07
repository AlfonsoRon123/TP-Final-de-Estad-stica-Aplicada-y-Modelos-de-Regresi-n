"""Web app del TP Integrador (EAyMR 2026): actividad física y enfermedad cardiovascular.

Correr localmente:   streamlit run app/app.py
Los modelos y resultados salen de app/artefactos/ (se generan con: python -m src.entrenar).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.causal import ARISTAS_DAG, cate_paciente, semaforo  # noqa: E402
from src.datos import CONFUSORES, MEDIADORES, armar_X, paciente_a_df  # noqa: E402
from src.explicar import explicar_paciente, proyectar_pca, rango_arboles  # noqa: E402

ART = RAIZ / "app" / "artefactos"
AZUL, ROJO, VERDE, NARANJA, GRIS = "#4C72B0", "#C44E52", "#55A868", "#DD8452", "#8C8C8C"
NOMBRES = {"age_years": "edad", "height": "altura", "weight": "peso", "bmi": "IMC", "ap_hi": "presión sistólica",
           "ap_lo": "presión diastólica", "cholesterol": "colesterol", "gluc": "glucosa", "smoke": "fuma",
           "alco": "alcohol", "active": "activo", "cardio": "cardio", "gender": "sexo", "male": "hombre",
           "chol_2": "colesterol alto", "chol_3": "colesterol muy alto", "gluc_2": "glucosa alta",
           "gluc_3": "glucosa muy alta"}

st.set_page_config(page_title="Ejercicio y corazón | TP EAyMR", page_icon="🫀", layout="wide")


def miles(n):
    return f"{n:,}".replace(",", ".")


@st.cache_resource
def cargar_modelos():
    return joblib.load(ART / "modelos.joblib")


@st.cache_data
def cargar_resultados():
    return json.loads((ART / "resultados.json").read_text(encoding="utf-8"))


R = cargar_resultados()
EXP, PCA_R, PRED, CAU = R["exploracion"], R["pca"], R["predictivo"], R["causal"]
UMBRAL = PRED["umbral"]
ATE = next(e["ate"] for e in CAU["estimaciones"] if e["metodo"] == "Regresión ajustada")


# ---------------------------------------------------------------- navegación
st.sidebar.title("🫀 Ejercicio y corazón")
pagina = st.sidebar.radio("Ir a", ["Inicio", "1. Explorar los datos", "2. Riesgo de un paciente",
                                   "3. ¿Y si hace ejercicio?"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("TP Integrador · Estadística Avanzada y Modelos de Regresión (EAyMR 2026) · Alfonso Ron")
st.sidebar.caption("Datos: Cardiovascular Disease Dataset (Kaggle), 68.586 pacientes después de limpiar.")
st.sidebar.caption("⚠️ Es un trabajo académico, no un consejo médico.")


# ---------------------------------------------------------------- inicio
def pag_inicio():
    st.title("¿Hacer actividad física reduce el riesgo de enfermedad cardiovascular?")
    st.markdown(
        "Esta web resume el TP integrador. Usa datos de **68.586 pacientes** y responde la pregunta en tres pasos: "
        "**mirar** los datos, **predecir** el riesgo de una persona y **estimar el efecto causal** del ejercicio.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pacientes con enfermedad", f"{EXP['tasa_cardio']:.0%}")
    c2.metric("Mejor modelo (Random Forest), ROC-AUC", f"{PRED['metricas']['Random Forest']['ROC-AUC']:.2f}")
    c3.metric("Efecto causal del ejercicio (ATE)", f"{ATE:+.1f} puntos",
              help="Ser activo baja la probabilidad de enfermedad en unos 4,4 puntos porcentuales, "
                   "comparando personas de igual edad, sexo, tabaco y alcohol.")
    st.divider()
    a, b, c = st.columns(3)
    with a:
        st.subheader("1. Explorar")
        st.write("Cómo son los pacientes, qué variables se asocian con la enfermedad y qué resume el PCA.")
    with b:
        st.subheader("2. Riesgo de un paciente")
        st.write("Cargás los datos de una persona y el modelo estima su probabilidad de tener la enfermedad "
                 "(**What-Is**: cómo está hoy).")
    with c:
        st.subheader("3. ¿Y si hace ejercicio?")
        st.write("Qué pasaría si la persona empezara a moverse (**What-If**): diagrama causal, efecto promedio, "
                 "efecto por grupos y pruebas de robustez.")
    st.info("👈 Elegí una sección en el menú de la izquierda.")
    with st.expander("La pregunta, en términos del curso"):
        st.markdown(
            "- **Tratamiento (T):** `active` (1 = hace actividad física).\n"
            "- **Resultado (Y):** `cardio` (1 = tiene enfermedad cardiovascular).\n"
            "- **Confusores (se ajustan):** edad, sexo, tabaco y alcohol: influyen en si alguien hace ejercicio "
            "y también en la enfermedad.\n"
            "- **Mediadores (no se ajustan):** IMC, colesterol, glucosa y presión: son parte del camino por el "
            "que el ejercicio actúa. Si los controláramos, borraríamos parte del efecto que queremos medir.")


# ---------------------------------------------------------------- 1. exploración
def pag_exploracion():
    st.title("1. Explorar los datos")
    t1, t2, t3 = st.tabs(["Variables", "Asociaciones", "PCA"])

    with t1:
        c1, c2 = st.columns([1, 2])
        with c1:
            var = st.selectbox("Variable continua", list(EXP["hist"]), format_func=lambda v: NOMBRES[v])
            normalizar = st.toggle("Comparar en % dentro de cada grupo", value=True)
            st.caption("Azul = sanos, rojo = con enfermedad. Si las dos formas se separan, la variable "
                       "ayuda a distinguirlos.")
        h = EXP["hist"][var]
        centros = (np.array(h["bordes"][:-1]) + np.array(h["bordes"][1:])) / 2
        fig = go.Figure()
        for c, nom, col in [("0", "sanos", AZUL), ("1", "con enfermedad", ROJO)]:
            y = np.array(h[c], dtype=float)
            fig.add_bar(x=centros, y=y / y.sum() * 100 if normalizar else y, name=nom, marker_color=col, opacity=0.6)
        fig.update_layout(barmode="overlay", bargap=0, height=380, xaxis_title=NOMBRES[var],
                          yaxis_title="% de pacientes" if normalizar else "pacientes", margin=dict(t=20))
        c2.plotly_chart(fig, width="stretch")

        st.subheader("Porcentaje con enfermedad según cada categoría")
        etiquetas = {"gender": {"1": "mujer", "2": "hombre"},
                     "cholesterol": {"1": "normal", "2": "alto", "3": "muy alto"},
                     "gluc": {"1": "normal", "2": "alta", "3": "muy alta"},
                     "smoke": {"0": "no", "1": "sí"}, "alco": {"0": "no", "1": "sí"}, "active": {"0": "no", "1": "sí"}}
        cols = st.columns(6)
        for col, (v, d) in zip(cols, EXP["categoricas"].items()):
            df = pd.DataFrame([{"cat": etiquetas[v][k], "tasa": x["tasa"] * 100, "n": x["n"]} for k, x in d.items()])
            f = px.bar(df, x="cat", y="tasa", text=df["tasa"].round(0).astype(int).astype(str) + "%",
                       color_discrete_sequence=[VERDE if v == "active" else AZUL], hover_data={"n": True})
            f.update_layout(height=260, title=NOMBRES[v], xaxis_title=None, yaxis_title=None, yaxis_range=[0, 80],
                            margin=dict(t=40, b=10, l=10, r=10))
            col.plotly_chart(f, width="stretch")
        st.caption("Ojo: que los activos tengan menos enfermedad todavía **no** prueba que el ejercicio la cause. "
                   "Eso se analiza en la sección 3.")

    with t2:
        metodo = st.radio("Correlación", ["Spearman (por rangos)", "Pearson (lineal)"], horizontal=True,
                          help="Spearman mide si dos variables suben juntas aunque no sea en línea recta y es robusta "
                               "a valores extremos. Pearson solo mide relación lineal.")
        c = EXP["corr"] if metodo.startswith("Spearman") else EXP["corr_pearson"]
        nombres = [NOMBRES[v] for v in c["vars"]]
        f = px.imshow(np.array(c["m"]), x=nombres, y=nombres, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                      text_auto=".2f", aspect="auto")
        f.update_layout(height=560, margin=dict(t=20))
        st.plotly_chart(f, width="stretch")
        st.caption(f"Correlación de {metodo.split()[0]} (de −1 a 1). Las dos dan parecido; donde difieren hay "
                   "relaciones no lineales o valores extremos (por ejemplo, la presión). "
                   "La fila **cardio** muestra que lo que más acompaña a la "
                   "enfermedad es la presión, la edad y el colesterol.")
        st.subheader("¿Activos y sedentarios son comparables?")
        pa = pd.DataFrame(EXP["por_actividad"]).T.rename(index={"0": "sedentarios", "1": "activos"})
        pa.columns = [NOMBRES[x] for x in pa.columns]
        st.dataframe(pa.style.format("{:.2f}"), width="stretch")
        st.caption("Los grupos difieren un poco en edad, tabaco y alcohol: por eso esas variables se tratan "
                   "como confusores en la parte causal.")

    with t3:
        st.markdown("El **PCA** resume 6 medidas del cuerpo (edad, altura, peso, IMC y las dos presiones) en pocos "
                    "ejes nuevos. Se ajustó **solo con Train** y se aplicó a Test.")
        ratio = np.array(PCA_R["var_ratio"])
        c1, c2 = st.columns(2)
        f = go.Figure()
        k = [f"PC{i + 1}" for i in range(len(ratio))]
        f.add_bar(x=k, y=PCA_R["autovalores"], name="autovalor", marker_color=AZUL)
        f.add_scatter(x=k, y=ratio.cumsum() * 100, name="% acumulado", yaxis="y2", mode="lines+markers",
                      line_color=NARANJA)
        f.add_hline(y=1, line_dash="dash", line_color=ROJO, annotation_text="Kaiser λ = 1")
        f.update_layout(title="Scree plot", height=380, yaxis_title="autovalor",
                        yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="% acumulado"),
                        legend=dict(orientation="h", y=-0.2), margin=dict(t=40))
        c1.plotly_chart(f, width="stretch")
        lo = pd.DataFrame(np.array(PCA_R["loadings"])[:3].T, index=[NOMBRES[v] for v in PCA_R["vars"]],
                          columns=["PC1", "PC2", "PC3"])
        f = px.imshow(lo, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                      title="Loadings (cuánto pesa cada variable en cada eje)")
        f.update_layout(height=380, margin=dict(t=40))
        c2.plotly_chart(f, width="stretch")
        st.success(f"Con **3 componentes** se explica el **{ratio[:3].sum():.0%}** de la variación. "
                   "**PC1 = tamaño corporal y presión** (todo positivo). "
                   "**PC2 = peso alto pero presión y edad bajas** (contraste).")
        s = PCA_R["scatter"]
        dfs = pd.DataFrame({"PC1": s["pc1"], "PC2": s["pc2"], "edad": s["edad"],
                            "sexo": np.where(np.array(s["male"]) == 1, "hombre", "mujer"),
                            "actividad": np.where(np.array(s["active"]) == 1, "activo", "sedentario"),
                            "grupo": np.where(np.array(s["cardio"]) == 1, "con enfermedad", "sano")})
        st.markdown("**Filtrá la muestra y ubicá un paciente en el plano**")
        fc1, fc2, fc3 = st.columns(3)
        e_min, e_max = int(dfs["edad"].min()), int(dfs["edad"].max())
        r_edad = fc1.slider("Edad", e_min, e_max, (e_min, e_max), key="pca_edad")
        sexos = fc2.multiselect("Sexo", ["mujer", "hombre"], ["mujer", "hombre"], key="pca_sexo")
        acts = fc3.multiselect("Actividad", ["activo", "sedentario"], ["activo", "sedentario"], key="pca_act")
        filtro = dfs["edad"].between(*r_edad) & dfs["sexo"].isin(sexos) & dfs["actividad"].isin(acts)
        dff = dfs[filtro]
        with st.expander("Proyectar un paciente nuevo en el plano PC1-PC2"):
            e1, e2, e3, e4, e5 = st.columns(5)
            pe = e1.number_input("Edad", 30, 70, 55, key="pca_pe")
            pa_ = e2.number_input("Altura (cm)", 120, 220, 165, key="pca_pa")
            pp = e3.number_input("Peso (kg)", 30, 200, 80, key="pca_pp")
            ph = e4.number_input("Presión alta", 80, 220, 140, step=5, key="pca_ph")
            pl = e5.number_input("Presión baja", 40, 140, 90, step=5, key="pca_pl")
            ver_pac = st.toggle("Mostrar el paciente en el gráfico", value=True, key="pca_ver")
        modelos = cargar_modelos()
        pac_pca = paciente_a_df(pe, False, pa_, pp, ph, pl, 1, 1, False, False, False)
        x_pac, y_pac = proyectar_pca(modelos["escalador_pca"], modelos["pca"], pac_pca)
        f = px.scatter(dff, x="PC1", y="PC2", color="grupo", opacity=0.45,
                       color_discrete_map={"sano": AZUL, "con enfermedad": ROJO}, hover_data=["edad", "sexo", "actividad"],
                       title=f"{miles(len(dff))} pacientes de Test en el plano PC1-PC2 (muestra filtrada)")
        f.update_traces(marker_size=5)
        if ver_pac:
            f.add_scatter(x=[x_pac], y=[y_pac], mode="markers", name="paciente nuevo",
                          marker=dict(symbol="star", size=20, color="black", line=dict(color="white", width=1)))
        f.update_layout(height=450, margin=dict(t=40))
        st.plotly_chart(f, width="stretch")
        if len(dff):
            st.caption(f"En la muestra filtrada: {dff['grupo'].eq('con enfermedad').mean():.0%} con enfermedad. "
                       f"Paciente nuevo: PC1 = {x_pac:+.2f}, PC2 = {y_pac:+.2f} (se usó el escalador y el PCA "
                       "ajustados con Train, solo `transform`).")
        m = PCA_R["medias_test"]
        st.caption(f"En promedio los enfermos están más a la derecha en PC1 ({m['1'][0]:+.2f} vs {m['0'][0]:+.2f}): "
                   "más tamaño corporal y presión, más riesgo. Pero las nubes se pisan mucho: el PCA resume, "
                   "no clasifica.")


# ---------------------------------------------------------------- 2. predictivo
def gauge(p, umbral):
    f = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".0f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
               "steps": [{"range": [0, umbral * 100], "color": "#cfe8d5"},
                         {"range": [umbral * 100, 50], "color": "#fbe7b5"},
                         {"range": [50, 100], "color": "#f4c2c2"}],
               "threshold": {"line": {"color": ROJO, "width": 3}, "value": umbral * 100}}))
    f.update_layout(height=250, margin=dict(t=10, b=10, l=30, r=30))
    return f


def pag_predictivo():
    st.title("2. Riesgo de un paciente (What-Is)")
    st.write("Cargá los datos de una persona. El modelo, entrenado con 54.868 pacientes, estima la probabilidad "
             "de que **hoy** tenga enfermedad cardiovascular.")
    modelos = cargar_modelos()
    izq, der = st.columns([1, 1.3], gap="large")
    with izq:
        with st.container(border=True):
            c1, c2 = st.columns(2)
            edad = c1.slider("Edad (años)", 39, 65, 52, help="En el dataset casi todos tienen entre 39 y 65 años.")
            sexo = c2.radio("Sexo", ["Mujer", "Hombre"], horizontal=True)
            altura = c1.number_input("Altura (cm)", 120, 220, 165)
            peso = c2.number_input("Peso (kg)", 30, 200, 75)
            ap_hi = c1.slider("Presión sistólica (la alta)", 80, 220, 130, step=5)
            ap_lo = c2.slider("Presión diastólica (la baja)", 40, 140, 85, step=5)
            niveles = {1: "normal", 2: "alto", 3: "muy alto"}
            col = c1.selectbox("Colesterol", [1, 2, 3], format_func=niveles.get)
            glu = c2.selectbox("Glucosa", [1, 2, 3], format_func=niveles.get)
            fuma = c1.toggle("Fuma")
            alco = c2.toggle("Toma alcohol")
            activo = st.toggle("Hace actividad física", value=False)
            nombre_modelo = st.radio("Modelo", ["Random Forest", "Logística"], horizontal=True,
                                     help="El Random Forest ganó el torneo de la Fase 3. La logística es más simple "
                                          "de explicar (odds ratios).")
    if ap_lo >= ap_hi:
        der.error("La presión baja tiene que ser menor que la alta.")
        return
    pac = paciente_a_df(edad, sexo == "Hombre", altura, peso, ap_hi, ap_lo, col, glu, fuma, alco, activo)
    modelo = modelos["rf" if nombre_modelo == "Random Forest" else "logistica"]
    p = float(modelo.predict_proba(armar_X(pac))[0, 1])
    imc = float(pac["bmi"].iloc[0])
    calib = PRED["calibracion"][nombre_modelo]
    k = int(np.argmin(np.abs(np.array(calib["pred"]) - p)))

    with der:
        st.plotly_chart(gauge(p, UMBRAL), width="stretch")
        if p >= 0.5:
            st.error(f"🔴 **Riesgo alto ({p:.0%}).** Más probable tener la enfermedad que no tenerla.")
        elif p >= UMBRAL:
            st.warning(f"🟡 **Riesgo para revisar ({p:.0%}).** Supera el umbral de alerta del {UMBRAL:.0%}: "
                       "conviene un control.")
        else:
            st.success(f"🟢 **Riesgo bajo ({p:.0%}).** Está debajo del umbral de alerta del {UMBRAL:.0%}.")
        if nombre_modelo == "Random Forest":
            lo_a, hi_a = rango_arboles(modelos["rf"], pac)
            st.markdown(f"**Rango entre los árboles del bosque (percentiles 10 a 90): {lo_a:.0%} a {hi_a:.0%}.** "
                        "Si es ancho, los árboles no se ponen de acuerdo y el caso es dudoso.")
        st.markdown(f"**¿La probabilidad está calibrada?** Sí: en Test, a los pacientes a los que el modelo les dio "
                    f"~{calib['pred'][k]:.0%}, la enfermedad la tenía el **{calib['real'][k]:.0%}** "
                    f"(Brier = {PRED['metricas'][nombre_modelo]['Brier']:.3f}; ver curva de calibración abajo).")
        st.caption(f"IMC calculado: {imc:.1f}. ¿Por qué el umbral es {UMBRAL:.0%} y no 50%? Porque no detectar a un "
                   f"enfermo se consideró {PRED['costos']['FN']} veces peor que una falsa alarma. Con ese umbral el "
                   f"modelo detecta al {PRED['metricas'][nombre_modelo]['recall_umbral']:.0%} de los enfermos.")

        # Explicación local: qué variables le suben o bajan el riesgo a ESTE paciente
        st.subheader("¿Qué le sube o le baja el riesgo a esta persona?")
        contrib = explicar_paciente(modelo, pac, PRED["referencia"]) * 100
        contrib = contrib[contrib.abs() > 0.05].sort_values()
        if len(contrib):
            f = go.Figure(go.Bar(x=contrib.values, y=[NOMBRES[v] for v in contrib.index], orientation="h",
                                 marker_color=[ROJO if x > 0 else VERDE for x in contrib.values],
                                 text=[f"{x:+.1f}" for x in contrib.values], textposition="outside", cliponaxis=False))
            f.update_layout(height=60 + 32 * len(contrib), xaxis_title="puntos de riesgo vs. un paciente típico",
                            margin=dict(t=10, b=10, l=10, r=60))
            st.plotly_chart(f, width="stretch")
        else:
            st.write("Esta persona tiene valores típicos en todo: ninguna variable mueve el riesgo.")
        st.caption("Cada barra: cuánto cambiaría la predicción si **esa** variable tuviera el valor típico de Train "
                   "(mujer, edad 54, IMC 26, presión 120/80, colesterol y glucosa normales, no fuma, no toma, activo/a) "
                   "y el resto quedara igual. Rojo = le sube el riesgo. Explica al **modelo**, no es un efecto causal.")

        # Simulador combinado: el efecto causal para este perfil
        st.subheader("¿Y si cambiara su actividad física?")
        cate, inf, sup, n_vec = cate_paciente(CAU["cate_grilla"], edad, sexo == "Hombre", fuma, alco)
        if not activo:
            nuevo = float(np.clip(p + cate / 100, 0, 1))
            st.markdown(f"Para personas como ella/él (misma edad, sexo, tabaco y alcohol), **empezar a hacer "
                        f"ejercicio cambia el riesgo en {cate:+.1f} puntos** en promedio (IC 95%: {inf:+.1f} a {sup:+.1f}; "
                        f"calculado sobre {miles(n_vec)} pacientes parecidos).")
            a, b = st.columns(2)
            a.metric("Riesgo hoy (sedentario)", f"{p:.0%}")
            b.metric("Riesgo estimado si fuera activo", f"{nuevo:.0%}", f"{(nuevo - p) * 100:+.1f} puntos",
                     delta_color="inverse")
        else:
            st.markdown(f"Ya es activo/a. Para su perfil, el ejercicio le está restando unos **{-cate:.1f} puntos** "
                        f"de riesgo (IC 95%: {inf:+.1f} a {sup:+.1f}). Si lo dejara, el riesgo subiría a "
                        f"~{np.clip(p - cate / 100, 0, 1):.0%}.")
        with st.expander("¿Por qué este número viene de la parte causal y no del modelo predictivo?"):
            st.markdown("El Random Forest aprende **asociaciones**: sirve para decir cómo está alguien hoy, pero no "
                        "para responder *qué pasaría si cambiamos algo*. Para eso usamos el **Causal Forest** "
                        "(Double Machine Learning) de la sección 3, que compara personas parecidas en los confusores. "
                        "La suma «riesgo hoy + efecto» es una aproximación pensada para ilustrar.")

    st.divider()
    t1, t2, t3 = st.tabs(["Torneo de modelos", "Qué variables usa", "Odds ratios (logística)"])
    with t1:
        tor = pd.DataFrame(PRED["torneo_notebook"], index=["Accuracy", "F1 macro", "ROC-AUC", "PR-AUC", "Brier"]).T
        c1, c2 = st.columns([1, 1])
        c1.dataframe(tor.style.format("{:.3f}").highlight_max(subset=["ROC-AUC", "PR-AUC"], color="#cfe8d5")
                     .highlight_min(subset=["Brier"], color="#cfe8d5"), width="stretch")
        c1.caption("Métricas en Test (20% de los pacientes, que ningún modelo vio al entrenar). Brier: más bajo es mejor.")
        f = go.Figure()
        for n, colr in [("Random Forest", VERDE), ("Logística", AZUL)]:
            f.add_scatter(x=PRED["roc"][n]["fpr"], y=PRED["roc"][n]["tpr"],
                          name=f"{n} (AUC {PRED['metricas'][n]['ROC-AUC']:.3f})", line_color=colr)
        f.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GRIS), showlegend=False)
        f.update_layout(title="Curva ROC (Test)", xaxis_title="falsas alarmas", yaxis_title="enfermos detectados",
                        height=360, margin=dict(t=40), legend=dict(x=0.45, y=0.1))
        c2.plotly_chart(f, width="stretch")
        f = go.Figure()
        for n, colr in [("Random Forest", VERDE), ("Logística", AZUL)]:
            cb = PRED["calibracion"][n]
            f.add_scatter(x=cb["pred"], y=cb["real"], name=n, mode="lines+markers", line_color=colr)
        f.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GRIS), name="calibración perfecta")
        f.update_layout(title="Curva de calibración (reliability diagram, Test)", height=380, margin=dict(t=40),
                        xaxis_title="probabilidad que dio el modelo", yaxis_title="proporción real con enfermedad")
        st.plotly_chart(f, width="stretch")
        st.caption("Cuanto más cerca de la diagonal, más se puede confiar en el porcentaje: si el modelo dice 30%, "
                   "de cada 100 pacientes así, ~30 están enfermos. El Random Forest está muy bien calibrado (se aparta menos "
                   "de 3 puntos de la diagonal); la logística se aparta hasta ~6 puntos en los extremos.")
    with t2:
        imp = pd.DataFrame(PRED["importancias"]).T.sort_values("perm")
        f = px.bar(imp, x="perm", y=[NOMBRES[v] for v in imp.index], orientation="h", color_discrete_sequence=[VERDE])
        f.update_layout(height=420, xaxis_title="caída del ROC-AUC al mezclar la variable (permutación en Test)",
                        yaxis_title=None, margin=dict(t=20))
        st.plotly_chart(f, width="stretch")
        st.caption("La presión sistólica es por lejos la más importante. Que `activo` pese poco **no** significa que "
                   "el ejercicio no sirva: importancia predictiva no es efecto causal.")
    with t3:
        o = pd.DataFrame(PRED["odds_ratios"]).T
        o.index = [NOMBRES[v] for v in o.index]
        f = go.Figure(go.Scatter(x=o["OR"], y=o.index, mode="markers", marker=dict(size=9, color=AZUL),
                                 error_x=dict(type="data", symmetric=False, array=o["sup"] - o["OR"],
                                              arrayminus=o["OR"] - o["inf"])))
        f.add_vline(x=1, line_dash="dash", line_color=GRIS)
        f.update_layout(height=420, xaxis_type="log", xaxis_title="odds ratio (IC 95%), escala log", margin=dict(t=20))
        st.plotly_chart(f, width="stretch")
        st.caption(f"OR > 1 sube el riesgo, OR < 1 lo baja. Ser activo: OR = {PRED['odds_ratios']['active']['OR']:.2f} "
                   "(las chances de enfermedad son ~21% menores, a igualdad del resto).")


# ---------------------------------------------------------------- 3. causal
def dot_dag():
    color = {"active": VERDE, "cardio": ROJO, **{z: AZUL for z in CONFUSORES}, **{m: NARANJA for m in MEDIADORES}}
    lineas = ['digraph { rankdir=LR; node [style=filled, fontcolor=white, shape=box, style="rounded,filled", '
              'fontname=Helvetica];']
    for n, c in color.items():
        lineas.append(f'"{n}" [label="{NOMBRES.get(n, n)}", fillcolor="{c}"];')
    lineas += [f'"{u}" -> "{v}";' for u, v in ARISTAS_DAG]
    return "\n".join(lineas) + "}"


def pag_causal():
    st.title("3. ¿Y si hace ejercicio? (What-If causal)")
    st.write("Acá ya no preguntamos *quién está enfermo* sino *qué pasaría si una persona empezara a hacer "
             "actividad física*. Para eso hace falta separar el efecto del ejercicio del de otras cosas.")
    t1, t2, t3, t4 = st.tabs(["Diagrama causal (DAG)", "Efecto promedio (ATE)", "Efecto por grupos (CATE)",
                              "Pruebas de robustez"])
    with t1:
        c1, c2 = st.columns([2, 1])
        c1.graphviz_chart(dot_dag(), width="stretch")
        c2.markdown("- 🟩 **Tratamiento:** activo\n- 🟥 **Resultado:** cardio\n"
                    "- 🟦 **Confusores** (se ajustan): edad, sexo, fuma, alcohol\n"
                    "- 🟧 **Mediadores** (no se ajustan): IMC, colesterol, glucosa, presión")
        c2.info(f"DoWhy identificó por **backdoor** el conjunto de ajuste "
                f"{{{', '.join(NOMBRES[v] for v in CAU['backdoor'])}}}: justo los confusores.")
        st.caption("Cada flecha significa «influye en». Si no ajustáramos por los confusores, compararíamos personas "
                   "distintas (por ejemplo, más jóvenes entre los activos) y el efecto quedaría sesgado.")
    with t2:
        est = pd.DataFrame(CAU["estimaciones"])
        f = go.Figure()
        for _, row in est.iterrows():
            colr = GRIS if row["metodo"].startswith("Ingenua") else VERDE
            err = None if pd.isna(row["inf"]) else dict(type="data", symmetric=False, array=[row["sup"] - row["ate"]],
                                                         arrayminus=[row["ate"] - row["inf"]])
            f.add_scatter(x=[row["ate"]], y=[row["metodo"]], mode="markers", marker=dict(size=12, color=colr),
                          error_x=err, showlegend=False)
        f.add_vline(x=0, line_dash="dash", line_color=GRIS)
        f.update_layout(height=340, xaxis_title="cambio en la probabilidad de enfermedad (puntos %)",
                        yaxis=dict(autorange="reversed"), margin=dict(t=20))
        st.plotly_chart(f, width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.metric("ATE (regresión ajustada)", f"{ATE:+.2f} pts")
        c2.metric("Regresión vs IPW", f"{CAU['dif_reg_ipw']:.1%}", help="Regla de cátedra: si difieren más de 15%, "
                  "revisar soporte común.")
        c3.metric("Riesgo relativo (activo / sedentario)", f"{CAU['e_value']['rr']:.3f}")
        st.success(f"**Conclusión:** todos los métodos coinciden: hacer actividad física baja la probabilidad de "
                   f"enfermedad en unos **{-ATE:.1f} puntos porcentuales** (de {CAU['p0']:.0%} a {CAU['p1']:.0%}). "
                   "Los intervalos no tocan el cero.")
        st.caption("Ingenua = comparar activos vs sedentarios sin ajustar. G-computation = predecir a todos como "
                   "activos y como sedentarios y restar. IPW = pesar por la probabilidad de ser activo. "
                   "Double ML = Machine Learning para limpiar a Y y a T de los confusores.")
    with t3:
        g = pd.DataFrame(CAU["cate_grilla"])
        st.markdown("El efecto no es igual para todos. Con un **Causal Forest** (EconML) estimamos el efecto "
                    "para cada perfil (**CATE**). Más negativo = el ejercicio ayuda más. "
                    "Acá mostramos el promedio entre pacientes reales parecidos al perfil elegido.")
        c1, c2 = st.columns([1, 2])
        with c1:
            sexo = st.radio("Sexo", ["Mujer", "Hombre"], horizontal=True, key="c_sexo")
            fuma = st.toggle("Fuma", key="c_fuma")
            alco = st.toggle("Toma alcohol", key="c_alco")
            edad = st.slider("Edad", 39, 65, 55, key="c_edad")
            cate, inf, sup, n_vec = cate_paciente(CAU["cate_grilla"], edad, sexo == "Hombre", fuma, alco)
            st.metric("Efecto del ejercicio para este perfil", f"{cate:+.1f} pts", help=f"IC 95%: {inf:+.1f} a {sup:+.1f}")
            st.caption(f"IC 95% (conservador): {inf:+.1f} a {sup:+.1f} puntos. "
                       f"Promedio sobre {miles(n_vec)} pacientes reales de ese "
                       "perfil (edad ±3 años). El intervalo es ancho: en un grupo chico hay mucha incertidumbre, "
                       "por eso la conclusión fuerte es el ATE.")
        sub = g[(g["age_years"] >= 39) & (g["male"] == int(sexo == "Hombre")) & (g["smoke"] == int(fuma))
                & (g["alco"] == int(alco))]
        f = go.Figure()
        f.add_scatter(x=np.r_[sub["age_years"], sub["age_years"][::-1]], y=np.r_[sub["sup"], sub["inf"][::-1]],
                      fill="toself", fillcolor="rgba(85,168,104,0.2)", line_width=0, name="IC 95% (conservador)")
        f.add_scatter(x=sub["age_years"], y=sub["cate"], line_color=VERDE, name="CATE")
        f.add_scatter(x=[edad], y=[cate], mode="markers", marker=dict(size=12, color=ROJO), name="elegido")
        f.add_hline(y=0, line_dash="dash", line_color=GRIS)
        f.add_hline(y=ATE, line_dash="dot", line_color=AZUL, annotation_text="ATE promedio")
        f.update_layout(height=380, xaxis_title="edad", yaxis_title="efecto (puntos %)", margin=dict(t=20))
        c2.plotly_chart(f, width="stretch")

        st.subheader("¿A quién conviene recomendarle un programa de ejercicio?")
        c1, c2 = st.columns([1, 2])
        costo = c1.slider("Recomendar si el beneficio supera (puntos %)", 0.0, 10.0, 2.0, 0.5,
                          help="Representa el costo del programa: solo vale la pena si baja el riesgo más que esto.")
        q = np.array(CAU["cate_cuantiles"])
        pct = float(np.interp(-costo, q, np.linspace(0, 1, len(q))))
        c1.metric("Pacientes a los que se les recomendaría", f"{pct:.0%}")
        c1.markdown(f"- Mujeres: {CAU['cate_por_sexo']['0']:+.1f} pts · Hombres: {CAU['cate_por_sexo']['1']:+.1f} pts\n"
                    f"- No fuman: {CAU['cate_por_fumar']['0']:+.1f} pts · Fuman: {CAU['cate_por_fumar']['1']:+.1f} pts")
        h = CAU["cate_hist"]
        b = np.array(h["bordes"])
        centros = (b[:-1] + b[1:]) / 2
        colores = [VERDE if x < -costo else GRIS for x in centros]
        f = go.Figure(go.Bar(x=centros, y=h["cnt"], marker_color=colores))
        f.add_vline(x=-costo, line_dash="dash", line_color=ROJO)
        f.update_layout(height=320, bargap=0, xaxis_title="efecto estimado del ejercicio (puntos %)",
                        yaxis_title="pacientes", margin=dict(t=20), showlegend=False)
        c2.plotly_chart(f, width="stretch")
        st.caption("Verde = pacientes cuyo beneficio esperado supera el costo elegido. Hombres y fumadores son los "
                   "que más se benefician.")
    with t4:
        st.markdown("Si el efecto es real, tiene que **sobrevivir** a estas pruebas de DoWhy. "
                    "Se considera que pasa cuando el p-valor es mayor a 0,05.")
        explicacion = {
            "random_common_cause": ("Confusor inventado", "Agregamos una variable al azar como si fuera confusor. "
                                    "El efecto no debería moverse."),
            "placebo_treatment_refuter": ("Tratamiento placebo", "Mezclamos al azar quién es activo. El efecto "
                                          "debería desaparecer (≈ 0)."),
            "data_subset_refuter": ("Submuestra del 80%", "Repetimos con el 80% de los datos. El efecto debería "
                                    "ser parecido."),
        }
        cols = st.columns(3)
        for col, rf in zip(cols, CAU["refutaciones"]):
            titulo, txt = explicacion[rf["prueba"]]
            ok = semaforo(rf["p"]) == "pasa"
            with col.container(border=True):
                st.markdown(f"### {'🟢' if ok else '🔴'} {titulo}")
                st.write(txt)
                st.markdown(f"Original: **{rf['original']:+.2f}** → nuevo: **{rf['nuevo']:+.2f}** · p = {rf['p']:.3f}")
        st.divider()
        c1, c2 = st.columns(2)
        ev = CAU["e_value"]
        c1.metric("E-value", f"{ev['e']:.2f}", help="Fuerza que tendría que tener un confusor oculto para borrar el efecto.")
        c1.caption(f"Un confusor que no medimos tendría que multiplicar por **{ev['e']:.2f}** tanto las chances de ser "
                   f"activo como las de enfermarse para anular el efecto (para tocar el límite del IC: {ev['e_ic']:.2f}). "
                   "Es un efecto modesto: una dieta o el nivel socioeconómico podrían llegar a eso.")
        pr = CAU["propensity"]
        c2.metric("Soporte común (propensity score)", f"{pr['min']:.2f} a {pr['max']:.2f}")
        c2.caption("Todos los pacientes tienen una probabilidad de ser activos entre 0,05 y 0,95: hay activos y "
                   "sedentarios parecidos para comparar (positividad ✓).")
        st.warning("**Limitaciones:** la actividad física es autodeclarada y de sí/no, el dataset es transversal "
                   "(una foto, no seguimiento en el tiempo) y puede haber confusores no medidos (dieta, ingresos).")


{"Inicio": pag_inicio, "1. Explorar los datos": pag_exploracion, "2. Riesgo de un paciente": pag_predictivo,
 "3. ¿Y si hace ejercicio?": pag_causal}[pagina]()
