from controllers.base import intentar, render
from models import entrenamiento


class Entrenar:
    def GET(self):
        return render("entrenar.html", error=None)

    def POST(self):
        _, error = intentar(entrenamiento.entrenar)
        return render("entrenar.html", error=error)
