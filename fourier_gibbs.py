"""Séries de Fourier et phénomène de Gibbs • cinq expériences.

Ouvre ce fichier dans VS Code, puis clique sur le triangle en haut à droite.
Installation si nécessaire : python -m pip install numpy matplotlib
Les cinq figures PNG et le tableau CSV vont dans le sous-dossier resultats.
Le carnet Jupyter autonome permet de refaire le même travail cellule par cellule.
"""
from pathlib import Path
import csv
import numpy as np
from numpy import pi
import matplotlib.pyplot as plt

# Tu peux changer ces quatre entiers, puis relancer le programme.
N_courbes = [1, 3, 10, 50]
N_zoom = [5, 15, 50]
delta = pi / 6                 # distance minimale aux deux sauts, entre 0 et π/2
rangs = 2 ** np.arange(11)      # 1, 2, 4, 8, ..., 1024


# Le créneau et ses coefficients de Fourier • questions 1 à 3
def creneau(x):
    """Créneau de période 2π, avec la valeur 0 aux multiples de π."""
    x = np.asarray(x, dtype=float)       # un nombre ou un tableau de nombres
    # sin(π) vaut environ 10⁻¹⁶ sur un ordinateur. On repère donc les
    # multiples entiers de π avant de prendre le signe du sinus.
    multiple_de_pi = (x == np.rint(x / pi) * pi)
    return np.where(multiple_de_pi, 0.0, np.sign(np.sin(x)))


def b(m):
    """Coefficient de Fourier du sinus de fréquence entière m ≥ 1."""
    # m % 2 est le reste de la division de m par 2.
    if m % 2 == 0:
        return 0.0
    return 4 / (pi * m)


def S(N, x):
    """Valeur de S_N en un point x ou sur toute une grille de points."""
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N doit être un entier strictement positif.")
    x = np.asarray(x, dtype=float)
    total = np.zeros_like(x)            # un compteur par abscisse
    for k in range(N):                  # k parcourt 0, 1, ..., N − 1
        m = 2 * k + 1                   # m parcourt 1, 3, ..., 2N − 1
        total += b(m) * np.sin(m * x)   # ajoute la même harmonique à tous les points
    return total


# Deux expressions de la dérivée et une intégrale • questions 7 et 8
def derivee(N, x):
    """Dérivée en un seul point, calculée en dérivant chaque sinus."""
    m = 2 * np.arange(N) + 1
    # La dérivation fait apparaître m, qui simplifie le 1/m du coefficient.
    return (4 / pi) * np.sum(np.cos(m * x))


def simpson(y, pas):
    """Intégrale approchée à partir d'une grille régulière de longueur impaire."""
    if len(y) < 3 or len(y) % 2 == 0:
        raise ValueError("Il faut un nombre pair de sous-intervalles.")
    # Poids successifs de Simpson : 1, 4, 2, 4, 2, ..., 4, 1.
    impairs = y[1:-1:2]     # indices 1, 3, ..., avant la dernière valeur
    pairs = y[2:-1:2]       # indices 2, 4, ..., avant la dernière valeur
    return pas / 3 * (y[0] + y[-1] + 4*np.sum(impairs) + 2*np.sum(pairs))


def S_integrale(N, x):
    """Seconde façon de calculer S_N(x) pour 0 ≤ x < π."""
    if not 0 <= x < pi:
        raise ValueError("Pour cette formule, choisir 0 ≤ x < π.")
    nombre = max(4096, 32 * N)      # augmenter la résolution quand le sinus oscille vite
    t = np.linspace(0, x, nombre + 1)
    # np.sinc(z) = sin(πz)/(πz), avec np.sinc(0) = 1.
    # Ce quotient est donc sin(2Nt)/sin(t), prolongé par 2N en zéro.
    quotient = 2 * N * np.sinc(2*N*t / pi) / np.sinc(t / pi)
    return (2 / pi) * simpson(quotient, x / nombre)


# Erreur maximale loin des sauts • question 11
def erreur_sur_segment(N, delta):
    """Maximum de |S_N(x) − 1| sur [δ, π − δ], à l'arrondi près."""
    if not 0 < delta < pi / 2:
        raise ValueError("Il faut 0 < δ < π/2.")
    # Les extrema de S_N sont aux bornes ou aux zéros de sa dérivée.
    # Dans ]0,π[, ces derniers sont les jπ/(2N) pour 1 ≤ j < 2N.
    points = np.arange(1, 2*N) * pi / (2*N)
    dedans = (delta < points) & (points < pi - delta)
    candidats = np.concatenate(([delta], points[dedans], [pi - delta]))
    return np.max(np.abs(S(N, candidats) - 1))


# Recherche du premier maximum • question 12
def premier_maximum(N):
    """Cherche numériquement le premier pic positif, sans utiliser sa position exacte."""
    # Le pas 1/N est inférieur à l'écart π/(2N) entre deux zéros de la dérivée.
    # En avançant de ce pas, on ne risque donc pas de sauter le premier pic.
    pas = 1 / N
    gauche, droite = 0.0, pas
    while derivee(N, droite) > 0:
        gauche = droite
        droite += pas

    # Dichotomie : à chaque tour on garde la moitié contenant le changement de signe.
    for _ in range(45):
        milieu = (gauche + droite) / 2
        if derivee(N, milieu) > 0:     # la courbe monte encore
            gauche = milieu
        else:                          # on a atteint ou dépassé le sommet
            droite = milieu
    x_pic = (gauche + droite) / 2
    return x_pic, S(N, x_pic)


# Une méthode indépendante pour calculer la limite • question 13
def limite_pic(nombre=4096):
    """Estime G par intégration, indépendamment des maxima numériques."""
    u = np.linspace(0, pi, nombre + 1)
    # Attention au π dans la définition de np.sinc !
    return (2 / pi) * simpson(np.sinc(u / pi), pi / nombre)


# Présentation des graphiques • tu peux passer directement à la fonction main
# Ces réglages ne changent que l'aspect des figures.
ENCRE, BLEU, VERT, ROUGE = "#172F46", "#265DBB", "#00776D", "#C64F27"
COULEURS = [BLEU, VERT, ROUGE]


def figure(titre, lignes=1):
    """Une mise en page commune aux cinq expériences."""
    plt.rcParams.update({
        "font.size": 10, "text.color": ENCRE, "axes.labelcolor": ENCRE,
        "axes.titlecolor": ENCRE, "axes.titleweight": "bold", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B9C9D7", "xtick.color": ENCRE, "ytick.color": ENCRE,
        "legend.frameon": False, "legend.fontsize": 9.5, "lines.linewidth": 2,
    })
    fig, axes = plt.subplots(lignes, 2, figsize=(11, 4.65 if lignes == 1 else 6.7))
    fig.subplots_adjust(left=0.078, right=0.972, bottom=0.15 if lignes == 1 else 0.10,
                        top=0.77 if lignes == 1 else 0.83, wspace=0.27, hspace=0.53)
    fig.suptitle(titre, x=0.035, y=0.966, ha="left", fontsize=16, weight="bold")
    for ax in axes.flat:
        ax.grid(color="#DEE7EE", linewidth=0.75)
        ax.set_axisbelow(True)
    return fig, axes.flat


def tracer_creneau(ax, bord):
    """Dessine séparément les deux plateaux pour éviter un trait vertical au saut."""
    ax.hlines(-1, -bord, 0, color=ENCRE, linestyle="--", linewidth=1.5)
    ax.hlines(1, 0, bord, color=ENCRE, linestyle="--", linewidth=1.5)
    ax.scatter([0, 0], [-1, 1], facecolor="white", edgecolor=ENCRE, s=30, zorder=5)
    ax.scatter(0, 0, color=ENCRE, s=22, zorder=5)
    if bord == pi:
        ax.scatter([-pi, pi], [-1, 1], facecolor="white", edgecolor=ENCRE, s=30, zorder=5)
        ax.scatter([-pi, pi], [0, 0], color=ENCRE, s=22, zorder=5)
    ax.set_xlim(-bord * 1.035, bord * 1.035)
    ax.set_ylim(-1.43, 1.43)
    ax.set_yticks([-1, 0, 1])


def main():
    """Lance les cinq expériences et enregistre les résultats à côté du script."""
    dossier = Path(__file__).resolve().parent / "resultats"
    dossier.mkdir(exist_ok=True)

    # Pour N = 2, on additionne le fondamental et la troisième harmonique.
    x_test = pi / 2
    print(f"S_2(π/2) calculé par la boucle   = {S(2, x_test):.8f}")
    print(f"S_2(π/2) calculé à la main       = {4 / pi * (1 - 1/3):.8f}")

    # 1. De la somme de sinus au créneau • questions 1 à 5
    # np.linspace(a, b, p) crée p abscisses régulièrement espacées, bornes incluses.
    x = np.linspace(-pi, pi, 5001)
    fig, axes = figure("01    Le créneau en pointillés et ses sommes de Fourier en bleu", 2)
    for ax, N in zip(axes, N_courbes):
        ax.plot(x, S(N, x), color=BLEU)
        tracer_creneau(ax, pi)
        ax.set_title(f"N = {N}   ·   dernière fréquence {2*N - 1}", loc="left")
        ax.set_xticks([-pi, -pi/2, 0, pi/2, pi], ["−π", "−π/2", "0", "π/2", "π"])
    fig.savefig(dossier / "01_sommes_partielles.png", dpi=180, facecolor="white")

    # Vérifier la dérivée, la formule intégrale et la convergence simple • questions 7 à 10
    point, n = pi / 3, 8
    print(f"Somme directe en π/3 pour N = 8      {S(n, point):.10f}")
    print(f"Formule intégrale au même point      {S_integrale(n, point):.10f}")
    print(f"Dérivée par la somme de cosinus      {derivee(n, point):.10f}")
    print(f"Dérivée avec le quotient de sinus    {2/pi*np.sin(2*n*point)/np.sin(point):.10f}")
    print("\n    N     S_N(π/2)     S_N(π/3)     S_N(1/N²)")
    for N in [2, 8, 32, 128, 512]:
        print(f"{N:5d}   {S(N, pi/2):10.7f}   {S(N, pi/3):10.7f}   {S(N, 1/N**2):10.7f}")

    # 2. Près du saut et sur un segment éloigné des sauts • questions 5, 6 et 11
    # Pour N fixé, le point 1/N² est positif, donc le créneau y vaut 1.
    erreurs_mobiles = np.array([abs(S(N, 1/N**2) - 1) for N in rangs])
    erreurs_segment = np.array([erreur_sur_segment(N, delta) for N in rangs])

    fig, (a, c) = figure("02    Que se passe-t-il quand on s’approche du saut ?")
    x = np.linspace(-0.45, 0.45, 3001)
    tracer_creneau(a, 0.45)
    for N, couleur in zip(N_zoom, COULEURS):
        a.plot(x, S(N, x), color=couleur, label=f"N = {N}", linewidth=1.7)
    a.set_title("Zoom autour de zéro", loc="left")
    a.set_xlabel("x en radians")
    a.legend(loc="lower right")

    c.loglog(rangs, erreurs_mobiles, "o-", color=ROUGE, label=r"En $x=1/N^2$")
    c.loglog(rangs, erreurs_segment, "o-", color=VERT, label=r"Maximum sur $[\delta,\pi-\delta]$")
    c.set_title(f"Erreur absolue pour δ = {delta:.3f} rad", loc="left")
    c.set_xlabel("Nombre de termes N")
    c.legend(loc="lower left")
    fig.savefig(dossier / "02_erreur_et_saut.png", dpi=180, facecolor="white")

    # 3. Mesurer la position et la hauteur du premier maximum • question 12
    pics = [premier_maximum(N) for N in rangs]
    positions = np.array([pic[0] for pic in pics])
    hauteurs = np.array([pic[1] for pic in pics])
    positions_exactes = pi / (2 * rangs)

    print("    N    x numérique       π/(2N)       N × x       hauteur")
    for N, x_pic, exact, hauteur in zip(rangs, positions, positions_exactes, hauteurs):
        print(f"{N:5d}    {x_pic:11.8f}   {exact:11.8f}   {N*x_pic:9.6f}    {hauteur:.9f}")

    fig, (a, c) = figure("03    Le premier pic se rapproche de zéro et reste au-dessus de 1")
    a.loglog(rangs, positions_exactes, color=BLEU, label=r"Théorie $\pi/(2N)$")
    a.loglog(rangs, positions, "o", color=ROUGE, markerfacecolor="white",
             markeredgewidth=1.8, label="Dichotomie")
    a.set_title("Position du premier maximum", loc="left")
    a.set_xlabel("Nombre de termes N")
    a.legend()

    c.semilogx(rangs, hauteurs, "o-", color=VERT)
    c.set_title(r"Hauteur $M_N=S_N(x_N)$", loc="left")
    c.set_xlabel("Nombre de termes N")
    c.ticklabel_format(axis="y", useOffset=False)
    c.annotate(f"{hauteurs[-1]:.6f}", (rangs[-1], hauteurs[-1]),
               xytext=(-6, 15), textcoords="offset points", ha="right", color=VERT)
    fig.savefig(dossier / "03_premier_maximum.png", dpi=180, facecolor="white")

    # 4. Estimer la hauteur limite et le dépassement • question 13
    G = limite_pic()
    # La hauteur du saut est 1 − (−1) = 2. Le dépassement du plateau est G − 1.
    print(f"G                           ≈ {G:.12f}")
    print(f"Dépassement du plateau      ≈ {G - 1:.12f}")
    print(f"Pourcentage du saut         ≈ {100 * (G - 1) / 2:.6f} %")

    fig, (a, c) = figure("04    La hauteur limite du pic se lit aussi comme une aire")
    u = np.linspace(0, pi, 501)
    y = (2 / pi) * np.sinc(u / pi)
    a.plot(u, y, color=VERT)
    a.fill_between(u, 0, y, color=VERT, alpha=0.15)
    a.text(0.13*pi, 0.21, f"G ≈ {G:.6f}", color=VERT, fontsize=14, weight="bold")
    a.set_xticks([0, pi/2, pi], ["0", "π/2", "π"])
    a.set(xlim=(0, pi), ylim=(0, 0.7), xlabel="u")
    a.set_title(r"Aire sous $u\mapsto (2/\pi)\,\sin(u)/u$", loc="left")

    # Changement de variable u = 2Nx : tous les premiers pics ont la même abscisse π.
    u = np.linspace(0, 3*pi, 1201)
    for N, couleur in zip([2, 4, 32], COULEURS):
        c.plot(u, S(N, u / (2*N)), color=couleur, label=f"N = {N}", linewidth=1.8)
    c.axhline(1, color=ENCRE, linestyle="--", linewidth=1.2)
    c.plot(pi, G, "o", color=ENCRE, markersize=5)
    c.annotate("G", (pi, G), xytext=(12, 8), textcoords="offset points", weight="bold")
    c.set_xticks([0, pi, 2*pi, 3*pi], ["0", "π", "2π", "3π"])
    c.set(xlim=(0, 3*pi), ylim=(0, 1.36), xlabel="u = 2Nx")
    c.set_title("Les pics après changement d’échelle", loc="left")
    c.legend(loc="lower right")
    fig.savefig(dossier / "04_constante_gibbs.png", dpi=180, facecolor="white")

    # 5. Vérifier la vitesse de convergence et la constante 1/12 • question 14
    # Si M_N − G ≈ C/N², multiplier par N² doit faire apparaître la constante C.
    ecarts = hauteurs - G
    normalises = rangs**2 * ecarts
    # On ajuste log(erreur) ≈ pente × log(N) + constante sur les six derniers rangs.
    # On limite N pour ne pas mesurer les arrondis dans la soustraction M_N − G.
    pente = np.polyfit(np.log(rangs[-6:]), np.log(np.abs(ecarts[-6:])), 1)[0]
    print(f"Pente mesurée : {pente:.6f}   (valeur attendue : −2)")
    print(f"N²(M_N − G)   : {normalises[-1]:.9f} pour N = {rangs[-1]}")
    print(f"1/12          : {1/12:.9f}")

    fig, (a, c) = figure("05    À quel rythme la hauteur du pic converge-t-elle ?")
    a.loglog(rangs, np.abs(ecarts), "o", color=VERT, label="Écart mesuré")
    a.loglog(rangs, 1 / (12*rangs**2), "--", color=ENCRE, label=r"$1/(12N^2)$")
    a.set_title(r"Écart $|M_N-G|$ en échelles logarithmiques", loc="left")
    a.set_xlabel("Nombre de termes N")
    a.legend()

    c.semilogx(rangs, normalises, "o-", color=BLEU, markersize=5, label=r"$N^2(M_N-G)$")
    c.axhline(1/12, color=ROUGE, linestyle="--", label="1/12")
    c.set_title("L’écart multiplié par N²", loc="left")
    c.set_xlabel("Nombre de termes N")
    c.ticklabel_format(axis="y", useOffset=False)
    c.legend(loc="upper right")
    fig.savefig(dossier / "05_vitesse_convergence.png", dpi=180, facecolor="white")

    # Contrôles rapides avec les paramètres fournis
    # Une assertion interrompt le programme si le résultat s'écarte de la référence.
    # np.isclose accepte un petit écart, car les calculs sur les réels sont arrondis.
    assert np.all(creneau(np.array([-pi, -pi/2, 0, pi/2, pi])) == [0, -1, 0, 1, 0])
    assert np.isclose(S(2, pi/2), 8 / (3*pi))
    assert np.isclose(S_integrale(8, pi/3), S(8, pi/3), atol=1e-10, rtol=0)
    assert np.allclose(positions, positions_exactes, atol=0, rtol=1e-12)
    assert np.all(np.diff(hauteurs) < 0)    # décroissance sur les rangs étudiés
    assert np.isclose(G, 1.178979744472, atol=1e-11, rtol=0)
    assert abs(normalises[-1] - 1/12) < 1e-6
    print("Les sept vérifications numériques sont réussies.")

    # Un point-virgule et des décimales avec virgule pour un tableur en français.
    donnees = zip(rangs, positions, positions_exactes, hauteurs, ecarts,
                  normalises, erreurs_segment, erreurs_mobiles)
    with (dossier / "mesures.csv").open("w", newline="", encoding="utf-8-sig") as fichier:
        tableau = csv.writer(fichier, delimiter=";")
        tableau.writerow(["N", "x mesuré", "π/(2N)", "M_N", "M_N - G", "N²(M_N - G)",
                          "Erreur maximale sur le segment", "Erreur en 1/N²"])
        for ligne in donnees:
            tableau.writerow([str(valeur).replace(".", ",") for valeur in ligne])
    print("Résultats enregistrés dans", dossier)
    plt.show()


# Ce test permet aussi de réutiliser les fonctions dans un autre fichier Python
# sans relancer automatiquement les cinq expériences.
if __name__ == "__main__":
    main()
