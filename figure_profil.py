"""Recrée le graphique du README à partir des fonctions du projet."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from fourier_gibbs import S, premier_maximum, limite_pic, BLEU, ENCRE, ROUGE, VERT


def dessiner():
    # Même intervalle et mêmes axes sur les trois graphiques pour comparer les pics.
    x = np.linspace(0, np.pi / 4, 2001)
    G = limite_pic()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.65))
    fig.subplots_adjust(left=0.052, right=0.977, wspace=0.19, bottom=0.25, top=0.72)
    fig.text(0.033, 0.9, "The first peak moves towards the jump", fontsize=20,
             weight="bold", color=ENCRE)
    fig.text(0.034, 0.815, "Fourier sums of a square wave     /     The dashed line marks the plateau at 1.",
             fontsize=12, color="#40596B")

    for ax, N in zip(axes, [4, 16, 64]):
        # Le point orange est obtenu par recherche du premier changement de signe de S'_N.
        position, hauteur = premier_maximum(N)
        ax.plot(x, S(N, x), color=BLEU, linewidth=2.2)
        ax.axhline(1, color=ENCRE, linestyle=(0, (5, 4)), linewidth=1.2)
        ax.plot(position, hauteur, "o", markersize=8, color=ROUGE, zorder=3,
                markeredgecolor="white", markeredgewidth=1)
        ax.set_xlim(0, np.pi/4)
        ax.set_ylim(0, 1.36)
        ax.set_xticks([0, np.pi/8, np.pi/4], ["0", "π/8", "π/4"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.tick_params(colors="#53677A", length=0, pad=6, labelsize=10)
        ax.set_title(f"N = {N}", loc="left", fontsize=14, color=ENCRE, weight="bold", pad=5)
        ax.set_title(f"peak at π/{2*N}", loc="right", fontsize=11, color="#40596B", pad=5)
        ax.text(0.94, 0.14, f"height  {hauteur:.5f}", ha="right", va="center",
                transform=ax.transAxes, fontsize=12.5, color=ROUGE, weight="bold")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#BDCEDB")
        ax.grid(axis="x", color="#E5EDF2", linewidth=0.8)
        ax.set_axisbelow(True)

    # Le saut va de −1 à +1, donc sa hauteur vaut 2.
    fig.text(0.034, 0.065, f"Limiting height  {G:.5f}          Overshoot  {100*(G-1)/2:.2f}% of the jump",
             fontsize=13, weight="bold", color=VERT)
    sortie = Path(__file__).resolve().parent / "resultats"
    sortie.mkdir(exist_ok=True)
    fig.savefig(sortie / "first_peak.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    dessiner()
