"""RF06: entrenamiento, comparación y evaluación de modelos."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from models import datos, estado, graficas
from models.preprocesamiento import SEMILLA, construir


def catalogo(tarea):
    if tarea == "regresion":
        return {
            "Referencia (media)": DummyRegressor(),
            "Regresión lineal": LinearRegression(),
            "Ridge": Ridge(alpha=1.0),
            "Bosque aleatorio": RandomForestRegressor(
                n_estimators=200, min_samples_leaf=3, random_state=SEMILLA),
        }
    return {
        "Referencia (clase mayoritaria)": DummyClassifier(),
        "Regresión logística": LogisticRegression(max_iter=3000),
        "Bosque aleatorio": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, random_state=SEMILLA),
    }


def entrenar():
    est = estado.leer()
    archivo = estado.ruta("particion.joblib")
    if "preproceso" not in est or not archivo.exists():
        raise datos.ErrorUsuario("Primero ejecuta el preprocesamiento.")
    p = joblib.load(archivo)
    X_ent, X_pru, y_ent, y_pru = p["X_ent"], p["X_pru"], p["y_ent"], p["y_pru"]
    regresion = est["tarea"] == "regresion"
    cv = (KFold if regresion else StratifiedKFold)(5, shuffle=True, random_state=SEMILLA)
    criterio = "r2" if regresion else "f1_macro"

    comparacion, tuberias = [], {}
    for nombre, algoritmo in catalogo(est["tarea"]).items():
        tuberia = Pipeline([("pre", construir(X_ent, **p["opciones"])), ("modelo", algoritmo)])
        # la selección se hace con validación cruzada en entrenamiento, nunca con la prueba
        puntajes = cross_val_score(clone(tuberia), X_ent, y_ent, cv=cv, scoring=criterio)
        tuberia.fit(X_ent, y_ent)
        tuberias[nombre] = tuberia
        comparacion.append({"modelo": nombre, "cv": round(float(puntajes.mean()), 4),
                            "cv_desv": round(float(puntajes.std()), 4),
                            "metricas": _metricas(tuberia, X_pru, y_pru, regresion)})

    candidatos = [c for c in comparacion if not c["modelo"].startswith("Referencia")]
    mejor = max(candidatos, key=lambda c: c["cv"])
    tuberia = tuberias[mejor["modelo"]]
    imp = permutation_importance(tuberia, X_pru, y_pru, n_repeats=10,
                                 random_state=SEMILLA, scoring=criterio)
    importancias = sorted(
        ({"variable": c, "valor": round(float(v), 4)}
         for c, v in zip(X_ent.columns, imp.importances_mean)),
        key=lambda d: d["valor"], reverse=True)

    coeficientes = []
    algoritmo = tuberia.named_steps["modelo"]
    if hasattr(algoritmo, "coef_") and np.atleast_2d(algoritmo.coef_).shape[0] == 1:
        nombres = tuberia.named_steps["pre"].get_feature_names_out()
        coeficientes = sorted(
            ({"variable": n, "valor": round(float(v), 4)}
             for n, v in zip(nombres, np.ravel(algoritmo.coef_))),
            key=lambda d: abs(d["valor"]), reverse=True)

    pred = tuberia.predict(X_pru)
    resultados = {
        "criterio": "R²" if regresion else "F1 macro", "comparacion": comparacion,
        "mejor": mejor["modelo"], "metricas": mejor["metricas"],
        "importancias": importancias, "coeficientes": coeficientes,
        "supera_referencia": mejor["cv"] > comparacion[0]["cv"] + 0.02,
        "grafica_importancia": graficas.importancia(importancias),
    }
    if regresion:
        resultados["grafica_evaluacion"] = graficas.real_vs_predicho(y_pru, pred)
    else:
        clases = list(tuberia.classes_)
        resultados["clases"] = clases
        resultados["matriz"] = confusion_matrix(y_pru, pred, labels=clases).tolist()

    campos = []
    for c in X_ent.columns:
        s = X_ent[c]
        if pd.api.types.is_numeric_dtype(s):
            campos.append({"nombre": c, "tipo": "numero", "min": float(s.min()),
                           "max": float(s.max()), "mediana": float(round(s.median(), 3))})
        else:
            campos.append({"nombre": c, "tipo": "categoria",
                           "opciones": sorted(map(str, s.dropna().unique())),
                           "moda": str(s.mode().iloc[0])})
    # BR04: se guarda la tubería completa (preprocesamiento + modelo)
    joblib.dump({"tuberia": tuberia, "campos": campos, "tarea": est["tarea"],
                 "objetivo": est["objetivo"], "nombre": mejor["modelo"],
                 "metricas": mejor["metricas"]}, estado.ruta("modelo.joblib"))
    est["resultados"] = resultados
    estado.guardar(est)
    return resultados


def _metricas(tuberia, X, y, regresion):
    pred = tuberia.predict(X)
    if regresion:
        m = {"MAE": mean_absolute_error(y, pred),
             "RMSE": np.sqrt(mean_squared_error(y, pred)), "R²": r2_score(y, pred)}
    else:
        comun = {"average": "macro", "zero_division": 0}
        m = {"Exactitud": accuracy_score(y, pred),
             "Exactitud balanceada": balanced_accuracy_score(y, pred),
             "Precisión": precision_score(y, pred, **comun),
             "Sensibilidad": recall_score(y, pred, **comun),
             "F1": f1_score(y, pred, **comun)}
        proba = tuberia.predict_proba(X)
        if len(tuberia.classes_) == 2:
            m["ROC AUC"] = roc_auc_score(y == tuberia.classes_[1], proba[:, 1])
        else:
            m["ROC AUC"] = roc_auc_score(y, proba, multi_class="ovr", labels=tuberia.classes_)
    return {k: round(float(v), 4) for k, v in m.items()}
