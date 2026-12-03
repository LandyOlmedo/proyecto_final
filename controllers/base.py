"""Utilidades comunes de los controladores."""
import logging
from pathlib import Path

import web
from jinja2 import Environment, FileSystemLoader, select_autoescape

from models import estado
from models.datos import ErrorUsuario

_plantillas = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent.parent / "templates"),
    autoescape=select_autoescape(["html"]))


def render(plantilla, **datos):
    web.header("Content-Type", "text/html; charset=utf-8")
    return _plantillas.get_template(plantilla).render(est=estado.leer(), **datos)


def intentar(accion):
    """Ejecuta una acción y devuelve (resultado, mensaje_de_error)."""
    try:
        return accion(), None
    except ErrorUsuario as e:
        return None, str(e)
    except Exception:
        logging.exception("Error inesperado")
        return None, "Ocurrió un error al procesar los datos. Revisa el archivo y la consola."
