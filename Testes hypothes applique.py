"""Chapitre 4 : tests d'hypothèses en finance et en assurance (seuil 5 %).

Auteur : KABLAN EZEKIEL
Installation : pip install matplotlib scipy
"""
import textwrap
from math import sqrt

import matplotlib.pyplot as plt
from scipy.stats import chi2, f, norm, t

ALPHA = 0.05


def student_moyenne():
    stat, d = (1.2 - 0) / (3 / sqrt(36)), t(35)
    return stat, d, "bilateral"


def z_moyenne():
    return (470_000 - 450_000) / (120_000 / sqrt(100)), norm(), "droite"


def khi2_droite():
    return 25 * 1.9**2 / 1.5**2, chi2(25), "droite"


def khi2_gauche():
    return 24 * 80**2 / 100**2, chi2(24), "gauche"


def welch(m1, s1, n1, m2, s2, n2):
    v1, v2 = s1**2 / n1, s2**2 / n2
    ddl = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    return (m1 - m2) / sqrt(v1 + v2), t(ddl), "bilateral"


def fisher(s1, n1, s2, n2):
    return s1**2 / s2**2, f(n1 - 1, n2 - 1), "bilateral"


TESTS = {
    "moyenne_finance": student_moyenne(),
    "moyenne_assurance": z_moyenne(),
    "variance_finance": khi2_droite(),
    "variance_assurance": khi2_gauche(),
    "portefeuilles": welch(1.4, 4, 60, 0.9, 3.5, 60),
    "regions": welch(520, 110, 80, 480, 100, 70),
    "risques_portefeuilles": fisher(5, 31, 3.5, 31),
    "dispersion_branches": fisher(150, 41, 100, 41),
}

INTERPRETATIONS = {
    "moyenne_finance": "La statistique tombe dans la zone de rejet : le rendement moyen diffère significativement de zéro. Cela ne garantit pas les gains futurs.",
    "moyenne_assurance": "La statistique dépasse de peu le seuil : la hausse du coût moyen est significative à 5 %, mais elle ne le serait pas à 1 %.",
    "variance_finance": "La statistique est dans la queue droite : les données indiquent une volatilité supérieure à la limite de 1,5 %.",
    "variance_assurance": "La statistique reste hors de la zone de rejet : on ne peut pas conclure que l'écart-type est passé sous 100 milliers.",
    "portefeuilles": "La statistique est proche du centre : l'écart de 0,5 point de rendement peut s'expliquer par le hasard.",
    "regions": "L'écart de coût moyen est significatif : une différenciation par région mérite d'être étudiée.",
    "risques_portefeuilles": "La statistique est juste sous le seuil : l'égalité des variances n'est pas rejetée, sans être pour autant démontrée.",
    "dispersion_branches": "La première branche a une dispersion significativement plus forte : elle demande davantage de prudence sur les réserves.",
}


def resultat(nom):
    """Retourne la statistique, les valeurs critiques, la p-value et la décision."""
    stat, d, sens = TESTS[nom]
    if sens == "droite":
        crit, p = [d.ppf(1 - ALPHA)], d.sf(stat)
        rejet = stat > crit[0]
    elif sens == "gauche":
        crit, p = [d.ppf(ALPHA)], d.cdf(stat)
        rejet = stat < crit[0]
    else:
        crit, p = [d.ppf(ALPHA / 2), d.ppf(1 - ALPHA / 2)], 2 * min(d.cdf(stat), d.sf(stat))
        rejet = stat < crit[0] or stat > crit[1]
    return stat, crit, p, rejet


def graphique(nom):
    stat, d, sens = TESTS[nom]
    _, crit, p, rejet = resultat(nom)
    a, b = d.ppf(0.001), max(d.ppf(0.999), stat * 1.1)
    x = [a + (b - a) * i / 500 for i in range(501)]
    y = d.pdf(x)
    if sens == "droite":
        zone = [v >= crit[0] for v in x]
    elif sens == "gauche":
        zone = [v <= crit[0] for v in x]
    else:
        zone = [v <= crit[0] or v >= crit[1] for v in x]
    plt.figure(figsize=(7, 4))
    plt.plot(x, y, color="navy")
    plt.fill_between(x, y, where=zone, color="orange", label="zone de rejet")
    plt.axvline(stat, color="red", label="statistique observée")
    plt.title(nom.replace("_", " "))
    plt.legend()
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.figtext(0.02, 0.02, textwrap.fill(INTERPRETATIONS[nom], 90), fontsize=9)
    plt.savefig(nom + ".png", dpi=150)
    plt.close()


def main():
    for nom in TESTS:
        stat, crit, p, rejet = resultat(nom)
        print(f"{nom}: stat={stat:.3f} critiques={[round(float(c), 3) for c in crit]} "
              f"p={p:.4f} -> {'rejet de H0' if rejet else 'non-rejet de H0'}")
        print("  " + INTERPRETATIONS[nom])
        graphique(nom)


if __name__ == "__main__":
    main()