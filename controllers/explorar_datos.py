import web

from controllers.base import intentar, render
from models import datos, estado, graficas


def _vista(error=None, mensaje=None):
    def analizar():
        df, avisos = datos.limpiar(datos.leer_datos())
        numericas = df.select_dtypes("number")
        descripcion = []
        if numericas.shape[1]:
            tabla = numericas.describe().T.round(2)
            descripcion = [[i] + list(r) for i, r in zip(tabla.index, tabla.values.tolist())]
        excluidas = datos.columnas_excluidas(df)
        utiles = [c for c in df.columns if c not in excluidas]
        return {
            "resumen": datos.resumen(df), "avisos": avisos, "descripcion": descripcion,
            "atipicos": datos.atipicos(df[utiles]), "excluidas": excluidas, "utiles": utiles,
            "objetivos": [(c, datos.tareas_posibles(df[c])) for c in utiles
                          if datos.tareas_posibles(df[c])],
            "distribuciones": graficas.distribuciones(df, utiles),
            "correlaciones": graficas.correlaciones(df[utiles]),
        }

    info, fallo = intentar(analizar)
    return render("explorar_datos.html", info=info, error=error or fallo, mensaje=mensaje)


class ExplorarDatos:
    def GET(self):
        return _vista()

    def POST(self):
        f = web.input(objetivo="", tarea="", variables=[], confirmar="")
        _, error = intentar(lambda: datos.guardar_seleccion(
            f.objetivo, f.variables, f.tarea, bool(f.confirmar)))
        return _vista(error, None if error else "Selección guardada. Continúa con el preprocesamiento.")
