# Sistema web de análisis y predicción con aprendizaje automático (salud y estilo de vida)

Proyecto de Fundamentos de Inteligencia Artificial. **Uso académico: no es un diagnóstico médico.**

## Instalación y ejecución (Python 3.12.10)

    python -m venv .venv
    .venv\Scripts\activate            (Windows)
    source .venv/bin/activate         (Linux / macOS)
    pip install -r requirements.txt
    python app.py

Abrir http://127.0.0.1:8080 (otro puerto: `python app.py 8081`).
Usar Python 3.12: web.py 0.62 no funciona con Python 3.13.

## Uso
1. **Cargar** un CSV (o los datos de ejemplo).
2. **Explorar** y elegir objetivo, tipo de problema y predictoras.
3. **Preprocesar**.
4. **Entrenar** y comparar modelos.
5. **Predecir**.

## Arquitectura MVC
| Capa | Carpeta | Contenido |
|---|---|---|
| Modelo | `models/` | datos, preprocesamiento, entrenamiento, predicción, gráficas, estado |
| Vista | `templates/`, `static/css/` | plantillas HTML (Jinja2) y estilos |
| Controlador | `controllers/`, `app.py` | una clase por pantalla y las rutas de web.py |

Los archivos generados (CSV cargado, datos procesados, `modelo.joblib`) quedan en `data/trabajo/`.

## Cumplimiento de requisitos
| Requisito | Dónde se cumple |
|---|---|
| RF01 Carga de CSV | `datos.cargar_csv`: extensión, tamaño, formato, mínimo de filas, vista previa |
| RF02 Revisión de datos | `datos.limpiar`, `datos.resumen`, `datos.atipicos` |
| RF03 Exploración | pantalla Explorar: estadísticas, distribuciones, correlaciones |
| RF04 Selección de variables | `datos.guardar_seleccion` |
| RF05 Preprocesamiento | `preprocesamiento.preparar`: imputación, codificación, escalamiento, atípicos, descarga |
| RF06 Entrenamiento | `entrenamiento.entrenar`: regresión o clasificación, comparación, guardado |
| RF07 Predicción | `prediccion.predecir` y variables importantes en Entrenar |
| BR01 | Se valida todo antes de entrenar |
| BR02 / BR07 | Se bloquean identificadores y columnas con nombre de dato personal |
| BR03 | Transformaciones descritas abajo y mostradas en pantalla |
| BR04 | Se guarda una sola tubería (preprocesamiento + modelo) |
| BR05 | Métricas sobre 20 % de prueba no usado para ajustar ni elegir |
| BR06 | Aviso en todas las páginas y en el resultado |

## Decisiones de diseño
- Duplicados y filas sin objetivo se eliminan.
- Faltantes: mediana o media (numéricos), valor más frecuente (categóricos).
- Categorías: one-hot. Numéricas: estandarización opcional. Atípicos: recorte opcional por rango intercuartil.
- División 80/20, semilla 42 (estratificada en clasificación).
- El modelo se elige por validación cruzada de 5 particiones en entrenamiento (R² o F1 macro) y se compara con una referencia trivial.
- La importancia por permutación se calcula en prueba; indica asociación, no causalidad.
- Se avisa cuando una predictora casi determina el objetivo (fuga de datos). Es una heurística: revisar siempre cómo se construyó cada columna.

## Limitaciones
- Aplicación local para un solo usuario, sin cuentas ni protección CSRF; no publicarla en internet.
- La detección de datos personales se basa en el nombre de la columna.
- `data/ejemplo_sintetico.csv` contiene datos **inventados**; sus métricas no dicen nada sobre salud real.

## Pruebas
    python -m unittest discover tests
