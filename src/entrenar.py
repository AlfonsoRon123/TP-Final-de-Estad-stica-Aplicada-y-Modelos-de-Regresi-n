"""Entrena los modelos y calcula todos los resultados que muestra la web app.

Reproduce lo del notebook (Fases 2B, 3 y 4) y guarda en app/artefactos/:
  - modelos.joblib  -> Random Forest, logística, escalador + PCA
  - resultados.json -> números y tablas chicas (sin datos individuales de pacientes)

Se corre una sola vez, con el CSV de Kaggle en data/raw/:
    python -m src.entrenar
Para actualizar solo exploración, PCA y calibración sin reentrenar (rápido):
    python -m src.entrenar --parcial
Tarda unos minutos (DoWhy y el Causal Forest son lo más lento).
"""
import json
import logging
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.datos import CONFUSORES, MEDIADORES, RAIZ, SEED, VARS_PCA, armar_X, cargar_raw, limpiar
from src.causal import e_value

warnings.filterwarnings("ignore")
logging.getLogger("dowhy").setLevel(logging.ERROR)
SALIDA = RAIZ / "app" / "artefactos"

# Hiperparámetros elegidos por RandomizedSearchCV en el notebook (Fase 3.5)
RF_PARAMS = dict(n_estimators=300, max_depth=10, min_samples_leaf=5, max_features=0.5)
C_FP, C_FN = 1, 3  # costo de una falsa alarma vs. un enfermo no detectado (Fase 3.7)


def r(x, d=4):
    return float(round(float(x), d))


def exploracion(df):
    res = {"n": int(len(df)), "tasa_cardio": r(df["cardio"].mean()), "tasa_activos": r(df["active"].mean())}
    continuas = {"age_years": (39, 66, 1), "bmi": (14, 60, 1), "ap_hi": (80, 220, 5), "ap_lo": (40, 140, 5),
                 "height": (120, 210, 2), "weight": (30, 200, 2)}
    hist = {}
    for v, (lo, hi, paso) in continuas.items():
        bordes = np.arange(lo, hi + paso, paso)
        hist[v] = {"bordes": bordes.tolist()}
        for c in [0, 1]:
            cnt, _ = np.histogram(df.loc[df["cardio"] == c, v].clip(lo, hi - 1e-9), bins=bordes)
            hist[v][str(c)] = cnt.tolist()
    res["hist"] = hist
    cat = {}
    for v in ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]:
        g = df.groupby(v)["cardio"].agg(["mean", "size"])
        cat[v] = {str(k): {"tasa": r(row["mean"]), "n": int(row["size"])} for k, row in g.iterrows()}
    res["categoricas"] = cat
    cols = ["age_years", "height", "weight", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc",
            "smoke", "alco", "active", "cardio"]
    res["corr"] = {"vars": cols, "m": df[cols].corr(method="spearman").round(3).values.tolist()}
    res["corr_pearson"] = {"vars": cols, "m": df[cols].corr(method="pearson").round(3).values.tolist()}
    # Activos vs sedentarios (comparabilidad de grupos)
    res["por_actividad"] = {str(k): {c: r(v, 3) for c, v in row.items()}
                            for k, row in df.groupby("active")[["age_years", "bmi", "ap_hi", "smoke", "alco",
                                                                  "cardio"]].mean().iterrows()}
    return res


def pca_resultados(df_train, df_test):
    esc = StandardScaler().fit(df_train[VARS_PCA])
    pca = PCA().fit(esc.transform(df_train[VARS_PCA]))
    Z = pca.transform(esc.transform(df_test[VARS_PCA]))
    muestra = np.random.default_rng(SEED).choice(len(Z), 2500, replace=False)
    res = {
        "vars": VARS_PCA,
        "autovalores": [r(x) for x in pca.explained_variance_],
        "var_ratio": [r(x) for x in pca.explained_variance_ratio_],
        "loadings": np.round(pca.components_, 3).tolist(),
        # Solo coordenadas PC1/PC2 redondeadas de una muestra de Test (no son datos crudos)
        "scatter": {"pc1": np.round(Z[muestra, 0], 2).tolist(), "pc2": np.round(Z[muestra, 1], 2).tolist(),
                    "cardio": df_test["cardio"].values[muestra].astype(int).tolist(),
                    # Para los filtros de la app (edad redondeada, sexo y actividad)
                    "edad": df_test["age_years"].values[muestra].round().astype(int).tolist(),
                    "male": (df_test["gender"].values[muestra] == 2).astype(int).tolist(),
                    "active": df_test["active"].values[muestra].astype(int).tolist()},
        "medias_test": {str(c): [r(Z[df_test["cardio"].values == c, k].mean(), 2) for k in [0, 1]] for c in [0, 1]},
    }
    return esc, pca, res


def predictivo(df_train, df_test):
    X_tr, X_te = armar_X(df_train), armar_X(df_test)
    y_tr, y_te = df_train["cardio"], df_test["cardio"]
    rf = RandomForestClassifier(oob_score=True, random_state=SEED, n_jobs=-1, **RF_PARAMS).fit(X_tr, y_tr)
    logi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)

    # Umbral por costos con las probabilidades OOB (solo Train)
    p_oob = rf.oob_decision_function_[:, 1]
    umbrales = np.linspace(0.05, 0.95, 91)
    costos = [C_FP * ((p_oob >= u) & (y_tr == 0)).sum() + C_FN * ((p_oob < u) & (y_tr == 1)).sum() for u in umbrales]
    umbral = float(round(umbrales[int(np.argmin(costos))], 2))

    metricas, roc = {}, {}
    for nombre, m in {"Random Forest": rf, "Logística": logi}.items():
        p = m.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, (p >= umbral).astype(int)).ravel()
        metricas[nombre] = {"Accuracy": r(accuracy_score(y_te, pred), 3), "F1 macro": r(f1_score(y_te, pred, average="macro"), 3),
                            "ROC-AUC": r(roc_auc_score(y_te, p), 3), "PR-AUC": r(average_precision_score(y_te, p), 3),
                            "Brier": r(brier_score_loss(y_te, p), 3),
                            "recall_umbral": r(tp / (tp + fn), 3), "precision_umbral": r(tp / (tp + fp), 3),
                            "matriz_umbral": [[int(tn), int(fp)], [int(fn), int(tp)]]}
        fpr, tpr, _ = roc_curve(y_te, p)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
        roc[nombre] = {"fpr": np.round(fpr[idx], 3).tolist(), "tpr": np.round(tpr[idx], 3).tolist()}

    # Torneo completo del notebook (Test), para la tabla
    torneo_nb = {"Random Forest": [0.730, 0.730, 0.798, 0.783, 0.182], "Logística": [0.726, 0.725, 0.792, 0.775, 0.187],
                 "Árbol podado": [0.724, 0.723, 0.775, 0.738, 0.188],
                 "Naive Bayes calibrado": [0.705, 0.705, 0.766, 0.735, 0.196],
                 "Naive Bayes": [0.693, 0.689, 0.766, 0.735, 0.234]}

    logit_sm = sm.Logit(y_tr, sm.add_constant(X_tr.astype(float))).fit(disp=0)
    ic = logit_sm.conf_int()
    odds = {v: {"OR": r(np.exp(logit_sm.params[v]), 3), "inf": r(np.exp(ic.loc[v, 0]), 3),
                "sup": r(np.exp(ic.loc[v, 1]), 3), "p": float(logit_sm.pvalues[v])} for v in X_tr.columns}

    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = {v: {"MDI": r(a, 3), "perm": r(b, 4)} for v, a, b in zip(X_tr.columns, rf.feature_importances_,
                                                                  perm.importances_mean)}
    res = {"umbral": umbral, "costos": {"FP": C_FP, "FN": C_FN}, "metricas": metricas, "roc": roc,
           "torneo_notebook": torneo_nb, "odds_ratios": odds, "importancias": imp, "oob": r(rf.oob_score_, 3),
           "rf_params": RF_PARAMS}
    return rf, logi, res


def extras_predictivo(rf, logi, df_train, df_test):
    """Curva de calibración en Test y paciente de referencia (para explicar casos en la app)."""
    X_te, y_te = armar_X(df_test), df_test["cardio"]
    calib = {}
    for nombre, m in {"Random Forest": rf, "Logística": logi}.items():
        p = m.predict_proba(X_te)[:, 1]
        real, pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        calib[nombre] = {"pred": np.round(pred, 3).tolist(), "real": np.round(real, 3).tolist()}
    referencia = {v: r(df_train[v].median(), 2) for v in ["age_years", "bmi", "ap_hi", "ap_lo"]}
    referencia.update({v: int(df_train[v].mode()[0]) for v in ["gender", "cholesterol", "gluc", "smoke", "alco",
                                                                "active"]})
    return {"calibracion": calib, "referencia": referencia}


def causal(df):
    from dowhy import CausalModel
    from econml.dml import CausalForestDML, LinearDML
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    from src.causal import ARISTAS_DAG

    d = df.copy()
    d["male"] = (d["gender"] == 2).astype(int)
    fz = " + ".join(CONFUSORES)
    T, Y = d["active"], d["cardio"]

    ingenuo = Y[T == 1].mean() - Y[T == 0].mean()
    reg = smf.ols(f"cardio ~ active + {fz}", data=d).fit(cov_type="HC3")
    ic_reg = reg.conf_int().loc["active"].values

    def g_comp(datos):
        m = smf.logit(f"cardio ~ active + {fz}", data=datos).fit(disp=0)
        return m.predict(datos.assign(active=1)).mean(), m.predict(datos.assign(active=0)).mean()
    p1, p0 = g_comp(d)
    boot = [np.subtract(*g_comp(d.sample(len(d), replace=True, random_state=b))) for b in range(50)]
    ic_g = np.percentile(boot, [2.5, 97.5])

    e = smf.logit(f"active ~ {fz}", data=d).fit(disp=0).predict(d)
    w1, w0 = T / e, (1 - T) / (1 - e)
    ipw = (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()

    dml = LinearDML(model_y=HistGradientBoostingRegressor(random_state=SEED),
                    model_t=HistGradientBoostingClassifier(random_state=SEED),
                    discrete_treatment=True, cv=5, random_state=SEED).fit(Y, T, X=None, W=d[CONFUSORES])
    lo, hi = dml.ate_interval()

    estimaciones = [
        {"metodo": "Ingenua (cruda)", "ate": r(ingenuo * 100, 2), "inf": None, "sup": None},
        {"metodo": "Regresión ajustada", "ate": r(reg.params["active"] * 100, 2),
         "inf": r(ic_reg[0] * 100, 2), "sup": r(ic_reg[1] * 100, 2)},
        {"metodo": "G-computation", "ate": r((p1 - p0) * 100, 2), "inf": r(ic_g[0] * 100, 2), "sup": r(ic_g[1] * 100, 2)},
        {"metodo": "IPW", "ate": r(ipw * 100, 2), "inf": None, "sup": None},
        {"metodo": "Double ML (LinearDML)", "ate": r(dml.ate() * 100, 2), "inf": r(lo * 100, 2), "sup": r(hi * 100, 2)},
    ]

    # DoWhy: modelar -> identificar -> estimar -> refutar
    modelo = CausalModel(data=d[CONFUSORES + MEDIADORES + ["active", "cardio"]].astype({"active": bool}),
                         treatment="active", outcome="cardio",
                         graph="digraph {" + "; ".join(f"{u} -> {v}" for u, v in ARISTAS_DAG) + "}")
    estimando = modelo.identify_effect(proceed_when_unidentifiable=True)
    est_lr = modelo.estimate_effect(estimando, method_name="backdoor.linear_regression")
    refut = []
    for nombre, extra in [("random_common_cause", {}), ("placebo_treatment_refuter", {"placebo_type": "permute"}),
                          ("data_subset_refuter", {"subset_fraction": 0.8})]:
        rr = modelo.refute_estimate(estimando, est_lr, method_name=nombre, num_simulations=20, random_seed=SEED, **extra)
        refut.append({"prueba": nombre, "original": r(rr.estimated_effect * 100, 2), "nuevo": r(rr.new_effect * 100, 2),
                      "p": r(rr.refutation_result["p_value"], 3)})

    # CATE con Causal Forest
    bosque = CausalForestDML(model_y=HistGradientBoostingRegressor(random_state=SEED),
                             model_t=HistGradientBoostingClassifier(random_state=SEED),
                             discrete_treatment=True, cv=5, n_estimators=200, min_samples_leaf=50,
                             random_state=SEED).fit(Y, T, X=d[CONFUSORES])
    d["cate"] = bosque.effect(d[CONFUSORES])
    # Tabla para el simulador: efecto promedio en pacientes REALES parecidos (mismo sexo, tabaco y alcohol,
    # edad +-3 años). El CATE de un perfil puntual es muy ruidoso; promediar vecinos lo estabiliza.
    filas = []
    for a in range(30, 66):
        for m in [0, 1]:
            for s in [0, 1]:
                for al in [0, 1]:
                    base = (d["male"] == m) & (d["smoke"] == s) & (d["alco"] == al)
                    for ventana in [3, 5, 8, 12]:  # si el grupo es chico, ampliamos la ventana de edad
                        vec = d[base & ((d["age_years"] - a).abs() <= ventana)]
                        if len(vec) >= 50:
                            break
                    resumen = bosque.effect_inference(vec[CONFUSORES]).population_summary(alpha=0.05)
                    lo_g, hi_g = resumen.conf_int_mean()
                    filas.append({"age_years": a, "male": m, "smoke": s, "alco": al, "n": int(len(vec)),
                                  "cate": round(float(resumen.mean_point) * 100, 3),
                                  "inf": round(float(np.ravel(lo_g)[0]) * 100, 3),
                                  "sup": round(float(np.ravel(hi_g)[0]) * 100, 3)})
    grilla = pd.DataFrame(filas)

    cnt, bordes = np.histogram(d["cate"] * 100, bins=50)
    por_edad = (d.groupby(pd.cut(d["age_years"], [29, 45, 50, 55, 60, 65]), observed=True)["cate"].mean() * 100)
    return {
        "estimaciones": estimaciones,
        "dif_reg_ipw": r(abs(reg.params["active"] - ipw) / abs(reg.params["active"]), 4),
        "backdoor": sorted(estimando.get_backdoor_variables()),
        "dowhy_lr": r(est_lr.value * 100, 2),
        "refutaciones": refut,
        "propensity": {"min": r(e.min(), 3), "max": r(e.max(), 3)},
        "e_value": {"rr": r(p1 / p0, 3), "e": r(e_value(p1 / p0), 2), "e_ic": r(e_value((p0 + ic_g[1]) / p0), 2)},
        "p0": r(p0, 4), "p1": r(p1, 4),
        "cate_grilla": grilla.to_dict(orient="list"),
        "cate_hist": {"cnt": cnt.tolist(), "bordes": np.round(bordes, 3).tolist()},
        "cate_por_edad": {str(k): r(v, 2) for k, v in por_edad.items()},
        "cate_por_sexo": {str(k): r(v * 100, 2) for k, v in d.groupby("male")["cate"].mean().items()},
        "cate_por_fumar": {str(k): r(v * 100, 2) for k, v in d.groupby("smoke")["cate"].mean().items()},
        "cate_por_alcohol": {str(k): r(v * 100, 2) for k, v in d.groupby("alco")["cate"].mean().items()},
        "cate_cuantiles": np.round(np.quantile(d["cate"] * 100, np.linspace(0, 1, 201)), 3).tolist(),
        "cate_medio": r(d["cate"].mean() * 100, 2),
    }


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    df = limpiar(cargar_raw())
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cardio"])
    if "--parcial" in sys.argv:
        # Actualiza solo exploración, PCA y extras predictivos usando los modelos ya entrenados
        # (no reentrena el bosque ni rehace la parte causal, que es lo lento).
        res = json.loads((SALIDA / "resultados.json").read_text(encoding="utf-8"))
        modelos = joblib.load(SALIDA / "modelos.joblib")
        res["exploracion"] = exploracion(df)
        _, _, res["pca"] = pca_resultados(df_train, df_test)
        res["predictivo"].update(extras_predictivo(modelos["rf"], modelos["logistica"], df_train, df_test))
        (SALIDA / "resultados.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("Listo (parcial):", SALIDA)
        return
    print("Exploración...")
    res = {"exploracion": exploracion(df)}
    print("PCA...")
    esc, pca, res["pca"] = pca_resultados(df_train, df_test)
    print("Modelos predictivos...")
    rf, logi, res["predictivo"] = predictivo(df_train, df_test)
    res["predictivo"].update(extras_predictivo(rf, logi, df_train, df_test))
    print("Causal (tarda)...")
    res["causal"] = causal(df)
    joblib.dump({"rf": rf, "logistica": logi, "escalador_pca": esc, "pca": pca}, SALIDA / "modelos.joblib", compress=3)
    (SALIDA / "resultados.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Listo:", SALIDA)


if __name__ == "__main__":
    main()
