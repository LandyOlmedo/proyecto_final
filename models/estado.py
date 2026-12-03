"""Rutas y estado de la sesión de trabajo (aplicación local de un solo usuario)."""
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DIR_TRABAJO = Path(os.environ.get("PROYECTO_IA_TRABAJO", BASE / "data" / "trabajo"))

def ruta(nombre):
    DIR_TRABAJO.mkdir(parents=True, exist_ok=True)
    return DIR_TRABAJO / nombre

def leer():
    archivo = ruta("estado.json")
    if not archivo.exists():
        return {}
    return json.loads(archivo.read_text(encoding="utf-8"))

def guardar(estado):
    ruta("estado.json").write_text(
        json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")

def actualizar(**cambios):
    estado = leer()
    estado.update(cambios)
    guardar(estado)
    return estado

def reiniciar():
    """Borra todo lo derivado de un dataset anterior."""
    for nombre in ("estado.json", "datos.csv", "particion.joblib", "modelo.joblib",
                   "datos_procesados.csv"):
        ruta(nombre).unlink(missing_ok=True)
