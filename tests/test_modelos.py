"""Pruebas de la lógica.  Uso:  python -m unittest discover tests"""
import os
import tempfile
import unittest

os.environ["PROYECTO_IA_TRABAJO"] = tempfile.mkdtemp()

from models import datos, entrenamiento, estado, prediccion, preprocesamiento  # noqa: E402

EJEMPLO = (estado.BASE / "data" / "ejemplo_sintetico.csv").read_bytes()
VARIABLES = ["edad", "genero", "estatura_cm", "peso_kg", "imc", "horas_actividad_semana",
             "horas_sueno", "calidad_dieta", "fumador"]


class Flujo(unittest.TestCase):
    def ejecutar(self, objetivo, tarea):
        datos.cargar_csv("ejemplo.csv", EJEMPLO)
        datos.guardar_seleccion(objetivo, VARIABLES, tarea)
        informe = preprocesamiento.preparar()
        resultado = entrenamiento.entrenar()
        entrada = {c["nombre"]: str(c.get("mediana", c.get("moda")))
                   for c in prediccion.cargar_modelo()["campos"]}
        return informe, resultado, entrada

    def test_regresion(self):
        informe, r, entrada = self.ejecutar("puntaje_riesgo", "regresion")
        self.assertEqual(informe["duplicados"], 8)
        self.assertGreater(r["metricas"]["R²"], 0.6)
        self.assertIsInstance(prediccion.predecir(entrada)["valor"], float)
        entrada["edad"] = "abc"
        with self.assertRaises(datos.ErrorUsuario):
            prediccion.predecir(entrada)
        entrada["edad"] = "120"
        self.assertTrue(prediccion.predecir(entrada)["avisos"])

    def test_clasificacion(self):
        _, r, entrada = self.ejecutar("nivel_riesgo", "clasificacion")
        self.assertIn("F1", r["metricas"])
        total = sum(p for _, p in prediccion.predecir(entrada)["probabilidades"])
        self.assertAlmostEqual(total, 100, delta=0.5)

    def test_reglas(self):
        df = datos.cargar_csv("ejemplo.csv", EJEMPLO)
        self.assertIn("id", datos.columnas_excluidas(df))
        with self.assertRaises(datos.ErrorUsuario):
            datos.guardar_seleccion("puntaje_riesgo", ["edad", "nivel_riesgo"], "regresion")
        for nombre, contenido in [("a.txt", EJEMPLO), ("a.csv", b""), ("a.csv", b"a,b\n1,2\n")]:
            with self.assertRaises(datos.ErrorUsuario):
                datos.cargar_csv(nombre, contenido)


if __name__ == "__main__":
    unittest.main()
