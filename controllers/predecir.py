import web

from controllers.base import intentar, render
from models import prediccion


def _vista(entrada=None):
    paquete, error = intentar(prediccion.cargar_modelo)
    salida = None
    if paquete and entrada is not None:
        salida, error = intentar(lambda: prediccion.predecir(entrada))
    campos = paquete["campos"] if paquete else []
    return render("predecir.html", campos=campos, valores=entrada or {},
                  salida=salida, error=error)


class Predecir:
    def GET(self):
        return _vista()

    def POST(self):
        # prefijo "c_" para que los nombres de columnas no choquen con parámetros internos
        f = web.input()
        return _vista({k[2:]: v for k, v in f.items() if k.startswith("c_")})
