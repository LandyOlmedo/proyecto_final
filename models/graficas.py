"""Gráficas en PNG incrustado (base64)."""
import base64
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

COLOR = "#2563a8"


def _png(fig):
    memoria = io.BytesIO()
    fig.tight_layout()
    fig.savefig(memoria, format="png", dpi=100)
    return "data:image/png;base64," + base64.b64encode(memoria.getvalue()).decode()


def _texto(t):
    return str(t).replace("$", r"\$")[:30]


def distribuciones(df, columnas):
    salida = []
    for col in columnas[:20]:
        fig = Figure(figsize=(4.2, 2.8))
        ax = fig.subplots()
        if df[col].dtype.kind in "if":
            ax.hist(df[col].dropna(), bins=25, color=COLOR)
        else:
            conteo = df[col].value_counts().head(10)
            ax.bar([_texto(i) for i in conteo.index], conteo.values, color=COLOR)
            ax.tick_params(axis="x", rotation=30)
        ax.set_title(_texto(col))
        ax.set_ylabel("Registros")
        salida.append({"nombre": col, "imagen": _png(fig)})
    return salida


def correlaciones(df):
    num = df.select_dtypes("number").iloc[:, :15]
    if num.shape[1] < 2:
        return None
    c = num.corr()
    fig = Figure(figsize=(8, 6.5))
    ax = fig.subplots()
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    etiquetas = [_texto(x) for x in c.columns]
    ax.set_xticks(range(len(c)), etiquetas, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), etiquetas)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.iat[i, j]
            ax.text(j, i, "" if v != v else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > .6 else "black")
    fig.colorbar(im)
    return _png(fig)


def importancia(datos):
    top = datos[:10][::-1]
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.barh([_texto(d["variable"]) for d in top], [d["valor"] for d in top], color=COLOR)
    ax.set_title("Importancia por permutación")
    ax.set_xlabel("Caída del desempeño al desordenar la variable")
    return _png(fig)


def real_vs_predicho(real, pred):
    fig = Figure(figsize=(5.5, 4.5))
    ax = fig.subplots()
    ax.scatter(real, pred, s=14, alpha=.6, color=COLOR)
    limites = [min(real.min(), pred.min()), max(real.max(), pred.max())]
    ax.plot(limites, limites, "--", color="#888")
    ax.set_xlabel("Valor real")
    ax.set_ylabel("Valor predicho")
    ax.set_title("Conjunto de prueba")
    return _png(fig)
