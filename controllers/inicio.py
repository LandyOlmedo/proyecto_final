from controllers.base import render


class Inicio:
    def GET(self):
        return render("inicio.html")
