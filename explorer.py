"""Déplace le curseur pour modifier N dans les deux graphiques à la fois.

Lance ce fichier dans VS Code après avoir extrait le dossier complet.
Le fichier fourier_gibbs.py doit rester à côté de celui-ci.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# On réutilise le calcul déjà écrit au lieu de le recopier.
from fourier_gibbs import S, figure, limite_pic, tracer_creneau, BLEU, VERT, ROUGE

pi = np.pi
G = limite_pic()
fig, (a, c) = figure("Déplace le curseur pour suivre le premier pic")
fig.set_size_inches(11, 5.7)
fig.subplots_adjust(bottom=0.28, top=0.79)

# À gauche, la fenêtre reste fixe. À droite, on zoome en même temps que N augmente.
x = np.linspace(-pi, pi, 5001)
u = np.linspace(0, 3*pi, 1201)
tracer_creneau(a, pi)
a.set_title("Une période du créneau", loc="left")
a.set_xticks([-pi, -pi/2, 0, pi/2, pi], ["−π", "−π/2", "0", "π/2", "π"])
a.set_xlabel("x en radians")
c.set_title("Zoom sur le premier pic", loc="left")
c.set(xlim=(0, 3*pi), ylim=(0, 1.4), xlabel="u = 2Nx")
c.set_xticks([0, pi, 2*pi, 3*pi], ["0", "π", "2π", "3π"])
c.axhline(1, color=VERT, linestyle="--", label="Plateau à 1", linewidth=1.4)
c.axhline(G, color=ROUGE, linestyle=":", label=f"Limite G ≈ {G:.5f}", linewidth=1.4)
c.legend(loc="lower right")

# Chaque plot renvoie une liste. [0] sélectionne la courbe que l'on va actualiser.
courbe = a.plot([], [], color=BLEU, linewidth=1.6)[0]
zoom = c.plot([], [], color=BLEU)[0]
pic = a.plot([], [], "o", color=ROUGE)[0]
pic_zoom = c.plot([], [], "o", color=ROUGE)[0]
mesure = fig.text(0.5, 0.145, "", ha="center", weight="bold", fontsize=11)

# Le minimum N = 2 assure que 0 ≤ u/(2N) < π partout dans le zoom.
zone = fig.add_axes([0.16, 0.052, 0.68, 0.05])
curseur = Slider(zone, "N", 2, 150, valinit=8, valstep=1, color=VERT, valfmt="%d")


def actualiser(valeur):
    """Met à jour les courbes et leurs sommets sans recréer la figure."""
    N = int(valeur)
    x_pic = pi / (2*N)
    hauteur = S(N, x_pic)
    courbe.set_data(x, S(N, x))
    zoom.set_data(u, S(N, u / (2*N)))
    pic.set_data([x_pic], [hauteur])
    pic_zoom.set_data([pi], [hauteur])
    pourcentage = 100 * (hauteur - 1) / 2
    mesure.set_text(f"N = {N}        x du pic = {x_pic:.6f}        "
                    f"Hauteur = {hauteur:.8f}        Dépassement = {pourcentage:.4f} % du saut")
    fig.canvas.draw_idle()


curseur.on_changed(actualiser)   # réagir à chaque mouvement du curseur
actualiser(curseur.val)          # remplir les deux graphiques dès l'ouverture
plt.show()
