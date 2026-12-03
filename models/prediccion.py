"""RF07: validación de la entrada y predicción con el modelo guardado."""
import math

import joblib
import numpy as np
import pandas as pd

from models import estado
from models.datos import ErrorUsuario


def cargar_modelo():
    archivo = estado.ruta("modelo.joblib")
    if not archivo.exists():
        raise ErrorUsuario("Todavía no hay un modelo entrenado.")
    return joblib.load(archivo)  # solo archivos generados por esta aplicación


def predecir(entrada):
    paquete = cargar_modelo()
    fila, errores, avisos = {}, [], []
    for campo in paquete["campos"]:
        nombre = campo["nombre"]
        valor = str(entrada.get(nombre, "")).strip()
        if valor == "":
            errores.append(f"Falta el valor de {nombre}.")
        elif campo["tipo"] == "numero":
            try:
                numero = float(valor.replace(",", "."))
            except ValueError:
                errores.append(f"{nombre} debe ser un número.")
                continue
            if not math.isfinite(numero) or (numero < 0 <= campo["min"]):
                errores.append(f"{nombre} tiene un valor imposible.")
                continue
            if not campo["min"] <= numero <= campo["max"]:
                avisos.append(f"{nombre} está fuera del rango de entrenamiento "
                              f"({campo['min']:g} a {campo['max']:g}); la predicción es poco fiable.")
            fila[nombre] = numero
        else:
            if valor not in campo["opciones"]:
                errores.append(f"{nombre} tiene una categoría no reconocida.")
                continue
            fila[nombre] = valor
    if errores:
        raise ErrorUsuario(" ".join(errores))
    X = pd.DataFrame([fila])
    for campo in paquete["campos"]:
        if campo["tipo"] == "categoria":
            X[campo["nombre"]] = X[campo["nombre"]].astype(object)
    tuberia = paquete["tuberia"]
    valor = tuberia.predict(X)[0]
    salida = {"avisos": avisos, "objetivo": paquete["objetivo"], "modelo": paquete["nombre"]}
    if paquete["tarea"] == "regresion":
        salida["valor"] = round(float(valor), 2)
        salida["error_tipico"] = paquete["metricas"]["MAE"]
    else:
        salida["valor"] = str(valor)
        proba = tuberia.predict_proba(X)[0]
        salida["probabilidades"] = [
            (str(c), round(100 * float(p), 1))
            for c, p in sorted(zip(tuberia.classes_, proba), key=lambda t: -t[1])]
    return salida
