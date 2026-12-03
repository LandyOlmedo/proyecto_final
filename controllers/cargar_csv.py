import web

from controllers.base import intentar, render
from models import datos
from models.estado import BASE


def _vista(df=None, error=None):
    previa = None
    if df is None:
        df, _ = intentar(datos.leer_datos)
    if df is not None:
        previa = {"columnas": list(df.columns), "filas_total": len(df),
                  "filas": df.head(10).astype(object).fillna("").values.tolist()}
    return render("cargar_csv.html", previa=previa, error=error)


class CargarCSV:
    def GET(self):
        return _vista()

    def POST(self):
        # se revisa el tamaño antes de leer el cuerpo de la petición
        if int(web.ctx.env.get("CONTENT_LENGTH") or 0) > datos.TAMANO_MAXIMO + 100_000:
            return _vista(error="El archivo supera el límite de 10 MB.")
        formulario = web.input(archivo={}, ejemplo="")
        if formulario.ejemplo:
            ejemplo = BASE / "data" / "ejemplo_sintetico.csv"
            df, error = intentar(lambda: datos.cargar_csv(ejemplo.name, ejemplo.read_bytes()))
        else:
            archivo = formulario.archivo
            nombre = getattr(archivo, "filename", "")
            df, error = intentar(lambda: datos.cargar_csv(
                nombre, archivo.file.read() if nombre else b""))
        return _vista(df, error)
