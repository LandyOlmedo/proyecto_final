"""Punto de entrada y rutas.  Uso:  python app.py"""
import sys

import web

from controllers.cargar_csv import CargarCSV
from controllers.entrenar import Entrenar
from controllers.explorar_datos import ExplorarDatos
from controllers.inicio import Inicio
from controllers.predecir import Predecir
from controllers.preprocesar import DescargarProcesados, Preprocesar

urls = (
    "/", "Inicio",
    "/cargar", "CargarCSV",
    "/explorar", "ExplorarDatos",
    "/preprocesar", "Preprocesar",
    "/descargar", "DescargarProcesados",
    "/entrenar", "Entrenar",
    "/predecir", "Predecir",
)

web.config.debug = False
app = web.application(urls, globals())

if __name__ == "__main__":
    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    # solo accesible desde esta computadora
    web.httpserver.runsimple(app.wsgifunc(web.httpserver.StaticMiddleware), ("127.0.0.1", puerto))
