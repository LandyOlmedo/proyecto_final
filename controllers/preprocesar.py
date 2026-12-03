import web

from controllers.base import intentar, render
from models import estado, preprocesamiento


class Preprocesar:
    def GET(self):
        return render("preprocesar.html", error=None)

    def POST(self):
        f = web.input(imputacion="median", escalar="", recortar="")
        _, error = intentar(lambda: preprocesamiento.preparar(
            f.imputacion, bool(f.escalar), bool(f.recortar)))
        return render("preprocesar.html", error=error)


class DescargarProcesados:
    def GET(self):
        archivo = estado.ruta("datos_procesados.csv")
        if not archivo.exists():
            raise web.notfound()
        web.header("Content-Type", "text/csv; charset=utf-8")
        web.header("Content-Disposition", "attachment; filename=datos_procesados.csv")
        return archivo.read_bytes()
