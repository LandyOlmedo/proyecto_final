"""RF01 a RF04: carga, validación, exploración y selección de variables."""
import io
import re
import unicodedata

import pandas as pd

from models import estado

TAMANO_MAXIMO = 10 * 1024 * 1024
MINIMO_FILAS = 30
# BR02 y BR07: patrones de columnas que no deben usarse
PATRON_ID = re.compile(r"^(id|folio|uuid|index|unnamed.*)$|(^id_)|(_id$)")
PATRON_SENSIBLE = re.compile(
    r"(nombre|apellido|name|correo|email|telefono|phone|curp|rfc|nss|direccion|address|passport)")
NO_NEGATIVAS = re.compile(r"(edad|age|peso|weight|estatura|altura|height|imc|bmi|horas|hours)")


class ErrorUsuario(ValueError):
    """Error cuyo mensaje puede mostrarse tal cual al usuario."""


def _normalizar(texto):
    plano = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return plano.strip().lower()


def cargar_csv(nombre, contenido):
    """RF01: valida el archivo, lo guarda y devuelve el DataFrame."""
    if not nombre or not contenido:
        raise ErrorUsuario("Selecciona un archivo CSV que no esté vacío.")
    if not nombre.lower().endswith(".csv"):
        raise ErrorUsuario("El archivo debe tener extensión .csv.")
    if len(contenido) > TAMANO_MAXIMO:
        raise ErrorUsuario("El archivo supera el límite de 10 MB.")
    if b"\x00" in contenido:
        raise ErrorUsuario("El archivo no parece ser texto CSV.")
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = contenido.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(texto), sep=None, engine="python")
    except Exception:
        raise ErrorUsuario("No se pudo leer el CSV. Revisa separadores y comillas.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise ErrorUsuario("El CSV debe tener al menos 2 columnas.")
    if len(df) < MINIMO_FILAS:
        raise ErrorUsuario(f"Se necesitan al menos {MINIMO_FILAS} registros.")
    estado.reiniciar()
    df.to_csv(estado.ruta("datos.csv"), index=False)
    estado.guardar({"archivo": nombre.replace("\\", "/").split("/")[-1]})
    return df


def leer_datos():
    archivo = estado.ruta("datos.csv")
    if not archivo.exists():
        raise ErrorUsuario("Primero carga un archivo CSV.")
    return pd.read_csv(archivo)


def limpiar(df):
    """Normaliza tipos y categorías. No calcula estadísticas, así que no hay fuga de datos."""
    df = df.copy()
    avisos = []
    for col in df.columns:
        serie = df[col]
        if pd.api.types.is_bool_dtype(serie):
            df[col] = serie.map({True: "Si", False: "No"}).astype(object)
            continue
        if not pd.api.types.is_numeric_dtype(serie):
            texto = serie.map(lambda v: v.strip() if isinstance(v, str) else v).astype(object)
            texto = texto.where(texto.notna() & (texto != ""), None)
            numeros = pd.to_numeric(texto, errors="coerce")
            presentes = texto.notna().sum()
            if presentes and numeros.notna().sum() / presentes >= 0.8:
                malos = int(presentes - numeros.notna().sum())
                if malos:
                    avisos.append(f"{col}: {malos} valores no numéricos se tratan como faltantes.")
                df[col] = numeros
                serie = df[col]
            else:
                # unifica variantes como "si", "SI " o "Sí" usando la forma más frecuente
                claves = texto.map(_normalizar, na_action="ignore")
                canon = texto.groupby(claves).agg(lambda s: s.mode().iloc[0])
                nuevo = claves.map(canon).astype(object)
                cambios = int((nuevo[texto.notna()] != texto[texto.notna()]).sum())
                if cambios:
                    avisos.append(f"{col}: {cambios} categorías escritas de forma distinta se unificaron.")
                df[col] = nuevo.where(texto.notna(), float("nan"))
                continue
        if NO_NEGATIVAS.search(_normalizar(col)):
            negativos = int((df[col] < 0).sum())
            if negativos:
                avisos.append(f"{col}: {negativos} valores negativos imposibles se tratan como faltantes.")
                df[col] = df[col].mask(df[col] < 0)
    df = df.replace([float("inf"), float("-inf")], float("nan"))
    return df, avisos


def columnas_excluidas(df):
    """BR02/BR07: columnas bloqueadas y motivo."""
    excluidas = {}
    for col in df.columns:
        n = _normalizar(col)
        if PATRON_SENSIBLE.search(n):
            excluidas[col] = "posible dato personal"
        elif PATRON_ID.search(n):
            excluidas[col] = "identificador"
        elif df[col].nunique(dropna=True) <= 1:
            excluidas[col] = "sin variación"
        elif (not pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 50):
            excluidas[col] = "texto con demasiados valores distintos"
        elif (pd.api.types.is_integer_dtype(df[col]) and df[col].is_unique
              and df[col].is_monotonic_increasing):
            excluidas[col] = "consecutivo (identificador)"
    return excluidas


def tareas_posibles(serie):
    numerica = pd.api.types.is_numeric_dtype(serie)
    unicos = serie.nunique()
    tareas = []
    if numerica and unicos > 10:
        tareas.append("regresion")
    if 2 <= unicos <= 10:
        tareas.append("clasificacion")
    return tareas


def resumen(df):
    """RF02/RF03: información general por columna."""
    columnas = []
    for col in df.columns:
        s = df[col]
        numerica = pd.api.types.is_numeric_dtype(s)
        columnas.append({
            "nombre": col, "tipo": "numérica" if numerica else "categórica",
            "faltantes": int(s.isna().sum()),
            "porcentaje": round(100 * s.isna().mean(), 1),
            "unicos": int(s.nunique()),
        })
    return {"filas": len(df), "num_columnas": df.shape[1],
            "duplicados": int(df.duplicated().sum()), "columnas": columnas}


def atipicos(df):
    """Detección de valores atípicos con la regla de 1.5 veces el rango intercuartil."""
    conteo = {}
    for col in df.select_dtypes("number").columns:
        q1, q3 = df[col].quantile([.25, .75])
        r = q3 - q1
        if r > 0:
            conteo[col] = int(((df[col] < q1 - 1.5 * r) | (df[col] > q3 + 1.5 * r)).sum())
    return conteo


def posible_fuga(df, objetivo, variables):
    """Predictoras que casi determinan al objetivo (probablemente derivadas de él)."""
    sospechosas = []
    for v in variables:
        d = df[[v, objetivo]].dropna()
        num_v = pd.api.types.is_numeric_dtype(d[v])
        num_o = pd.api.types.is_numeric_dtype(d[objetivo])
        if num_v and num_o:
            fuerza = d[v].corr(d[objetivo]) ** 2
        elif num_v or num_o:
            numero, grupo = (v, objetivo) if num_v else (objetivo, v)
            media = d[numero].mean()
            total = ((d[numero] - media) ** 2).sum()
            medias = d.groupby(grupo)[numero].transform("mean")
            fuerza = ((medias - media) ** 2).sum() / total if total else 0
        else:
            repetidos = d.groupby(v)[objetivo].transform("size") > 1
            puro = d.groupby(v)[objetivo].transform("nunique") == 1
            fuerza = float((repetidos & puro).mean())
        if fuerza >= 0.75:
            sospechosas.append(v)
    return sospechosas


def guardar_seleccion(objetivo, variables, tarea, confirmar=False):
    """RF04."""
    df, _ = limpiar(leer_datos())
    excluidas = columnas_excluidas(df)
    if objetivo not in df.columns:
        raise ErrorUsuario("Elige una variable objetivo.")
    if objetivo in excluidas:
        raise ErrorUsuario(f"'{objetivo}' no puede ser objetivo: {excluidas[objetivo]}.")
    if tarea not in tareas_posibles(df[objetivo]):
        raise ErrorUsuario(
            "El tipo de problema no corresponde al objetivo. Regresión requiere un número con "
            "más de 10 valores; clasificación, entre 2 y 10 categorías.")
    variables = [v for v in variables if v in df.columns and v != objetivo and v not in excluidas]
    if not variables:
        raise ErrorUsuario("Selecciona al menos una variable predictora válida.")
    sospechosas = posible_fuga(df, objetivo, variables)
    if sospechosas and not confirmar:
        raise ErrorUsuario(
            f"Posible fuga de datos: {', '.join(sospechosas)} casi determina el objetivo. "
            "Desmárcala, o marca la casilla de confirmación si es un dato disponible antes "
            "de conocer el resultado.")
    previo = estado.leer()
    for nombre in ("particion.joblib", "modelo.joblib", "datos_procesados.csv"):
        estado.ruta(nombre).unlink(missing_ok=True)
    estado.guardar({"archivo": previo.get("archivo"), "objetivo": objetivo,
                    "variables": variables, "tarea": tarea})
