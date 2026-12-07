"""Web app del TP Integrador (Streamlit).

Correr con:  streamlit run app/app.py
Por ahora es solo el esqueleto con los 3 módulos que pide el enunciado.
"""
import streamlit as st

st.set_page_config(page_title="TP Integrador: Cardio", layout="wide")
st.title("Actividad física y enfermedad cardiovascular")

tab1, tab2, tab3 = st.tabs(["1. Exploración y PCA", "2. Predictivo (What-Is)", "3. Causal (What-If)"])

with tab1:
    st.info("Pendiente: gráficos descriptivos, correlaciones y PCA.")

with tab2:
    st.info("Pendiente: el paciente carga sus datos y el mejor modelo predice el riesgo.")

with tab3:
    st.info("Pendiente: DAG, efecto causal (ATE), efectos por subgrupo (CATE) y semáforo de refutaciones.")
