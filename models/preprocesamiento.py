"""RF05: preprocesamiento. Todo se ajusta SOLO con entrenamiento (sin fuga de datos)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from models import datos, estado

SEMILLA = 42


class RecortarAtipicos(BaseEstimator, TransformerMixin):
    """Limita cada columna a [Q1 - 1.5·RIC, Q3 + 1.5·RIC] según el entrenamiento."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        ric = q3 - q1
        self.bajo_ = np.where(ric > 0, q1 - 1.5 * ric, -np.inf)
        self.alto_ = np.where(ric > 0, q3 + 1.5 * ric, np.inf)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.bajo_, self.alto_)

    def get_feature_names_out(self, nombres=None):
        return np.asarray(nombres, dtype=object)


def construir(X, imputacion="median", escalar=True, recortar=False):
    numericas = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categoricas = [c for c in X.columns if c not in numericas]
    pasos = [("imputar", SimpleImputer(strategy=imputacion, keep_empty_features=True))]
    if recortar:
        pasos.append(("recortar", RecortarAtipicos()))
    if escalar:
        pasos.append(("escalar", StandardScaler()))
    bloques = []
    if numericas:
        bloques.append(("num", Pipeline(pasos), numericas))
    if categoricas:
        bloques.append(("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categoricas))
    return ColumnTransformer(bloques, verbose_feature_names_out=False)


def preparar(imputacion="median", escalar=True, recortar=False):
    est = estado.leer()
    if "objetivo" not in est:
        raise datos.ErrorUsuario("Primero selecciona las variables.")
    if imputacion not in ("median", "mean"):
        raise datos.ErrorUsuario("Método de imputación no válido.")
    df, _ = datos.limpiar(datos.leer_datos())
    originales = len(df)
    df = df.drop_duplicates()
    duplicados = originales - len(df)
    antes_obj = len(df)
    df = df.dropna(subset=[est["objetivo"]])
    sin_objetivo = antes_obj - len(df)
    if len(df) < datos.MINIMO_FILAS:
        raise datos.ErrorUsuario("Quedan muy pocos registros después de la limpieza.")
    X = df[est["variables"]].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    y = df[est["objetivo"]]
    estratos = None
    if est["tarea"] == "clasificacion":
        y = y.astype(str)
        if y.value_counts().min() < 5:
            raise datos.ErrorUsuario("Cada clase del objetivo necesita al menos 5 registros.")
        estratos = y
    X_ent, X_pru, y_ent, y_pru = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=estratos)

    pre = construir(X_ent, imputacion, escalar, recortar)
    T_ent = pre.fit_transform(X_ent)
    T_pru = pre.transform(X_pru)
    nombres = list(pre.get_feature_names_out())
    procesado = pd.DataFrame(np.vstack([T_ent, T_pru]), columns=nombres).round(5)
    procesado["__objetivo__"] = list(y_ent) + list(y_pru)
    procesado["__conjunto__"] = ["entrenamiento"] * len(X_ent) + ["prueba"] * len(X_pru)
    procesado.to_csv(estado.ruta("datos_procesados.csv"), index=False)

    opciones = {"imputacion": imputacion, "escalar": escalar, "recortar": recortar}
    joblib.dump({"X_ent": X_ent, "X_pru": X_pru, "y_ent": y_ent, "y_pru": y_pru,
                 "opciones": opciones}, estado.ruta("particion.joblib"))
    informe = {
        "filas_originales": originales, "duplicados": duplicados,
        "sin_objetivo": sin_objetivo, "entrenamiento": len(X_ent), "prueba": len(X_pru),
        "faltantes_antes": int(X.isna().sum().sum()), "faltantes_despues": 0,
        "columnas_antes": X.shape[1], "columnas_despues": len(nombres),
        "antes": _describir(X_ent),
        "despues": _describir(pd.DataFrame(T_ent, columns=nombres)),
        **opciones,
    }
    estado.ruta("modelo.joblib").unlink(missing_ok=True)
    est.pop("resultados", None)
    est["preproceso"] = informe
    estado.guardar(est)
    return informe


def _describir(df):
    d = df.select_dtypes("number").describe().T
    return [{"nombre": i, "media": round(float(r["mean"]), 3), "desv": round(float(r["std"]), 3),
             "min": round(float(r["min"]), 3), "max": round(float(r["max"]), 3)}
            for i, r in d.iterrows()]
