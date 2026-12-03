"""Genera un CSV SINTÉTICO (datos inventados) solo para probar la aplicación."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
edad = rng.integers(18, 75, n)
genero = rng.choice(["Femenino", "Masculino"], n)
estatura = rng.normal(167, 9, n).round(1)
peso = rng.normal(74, 13, n).round(1)
imc = (peso / (estatura / 100) ** 2).round(1)
actividad = rng.gamma(2, 1.8, n).round(1)
sueno = rng.normal(7, 1.1, n).clip(3, 11).round(1)
dieta = rng.choice(["Baja", "Media", "Alta"], n, p=[.3, .45, .25])
tabaco = rng.choice(["No", "Si"], n, p=[.75, .25])
riesgo = (10 + .35 * edad + 1.4 * (imc - 22) - 1.8 * actividad - 2 * (sueno - 7)
          + 9 * (tabaco == "Si") + np.select([dieta == "Baja", dieta == "Alta"], [6, -5], 0)
          + rng.normal(0, 5, n)).clip(0, 100).round(1)
df = pd.DataFrame({
    "id": np.arange(1, n + 1), "edad": edad, "genero": genero, "estatura_cm": estatura,
    "peso_kg": peso, "imc": imc, "horas_actividad_semana": actividad, "horas_sueno": sueno,
    "calidad_dieta": dieta, "fumador": tabaco, "puntaje_riesgo": riesgo,
    "nivel_riesgo": pd.cut(riesgo, [-1, 20, 35, 101], labels=["Bajo", "Medio", "Alto"]),
})
for col in ["horas_sueno", "peso_kg", "calidad_dieta"]:
    df.loc[rng.choice(n, 20, replace=False), col] = np.nan
df = pd.concat([df, df.sample(8, random_state=1)])
destino = Path(__file__).resolve().parent.parent / "data" / "ejemplo_sintetico.csv"
df.to_csv(destino, index=False)
print("Creado:", destino)
