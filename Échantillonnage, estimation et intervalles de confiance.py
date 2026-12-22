"""Chapitre 3 : estimation, TCL et intervalles de confiance (finance et assurance).

Auteur : KABLAN EZEKIEL
Installation : pip install matplotlib scipy
"""
from math import sqrt
from statistics import mean, stdev

import textwrap

import matplotlib.pyplot as plt
from scipy.stats import chi2, norm, t


def ic_student(m, s, n, niveau=0.95):
    e = t.ppf((1 + niveau) / 2, n - 1) * s / sqrt(n)
    return m - e, m + e


def ic_normal(m, sigma, n, niveau=0.95):
    e = norm.ppf((1 + niveau) / 2) * sigma / sqrt(n)
    return m - e, m + e


def ic_variance(s, n, niveau=0.95):
    a = 1 - niveau
    return tuple((n - 1) * s**2 / chi2.ppf(q, n - 1) for q in (1 - a / 2, a / 2))


def densite(nom, titre, f, a, b, zone, unite):
    x = [a + (b - a) * i / 400 for i in range(401)]
    y = [f(v) for v in x]
    plt.figure(figsize=(7, 4))
    plt.plot(x, y, color="navy")
    plt.fill_between(x, y, where=[zone(v) for v in x], color="orange", alpha=0.6)
    plt.title(titre); plt.xlabel(unite); plt.ylabel("densité")
    finir(nom)


def barres(nom, titre, donnees, unite):
    plt.figure(figsize=(7, 4))
    plt.bar(range(1, len(donnees) + 1), donnees, color="steelblue")
    plt.axhline(mean(donnees), color="orange", label="moyenne")
    plt.title(titre); plt.xlabel("observation"); plt.ylabel(unite); plt.legend()
    finir(nom)


INTERPRETATIONS = {
    'estimation_finance': 'La moyenne de 1 % masque de fortes variations. Avec 8 mois, son erreur standard (0,707 %) reste élevée.',
    'estimation_assurance': 'Le sinistre de 500 milliers tire la moyenne vers le haut. Six observations donnent une estimation peu précise.',
    'tcl_finance': 'Même avec un rendement vrai positif, la moyenne observée sur 100 jours est négative dans 29,69 % des cas.',
    'tcl_assurance': 'La mutualisation concentre la charge autour de 20 millions ; les primes de 26 millions sont dépassées dans 6,68 % des cas.',
    'ic_finance': 'Le centre orange fixe les quantiles à 95 %. L’intervalle obtenu exclut zéro : le rendement moyen est significativement positif à 5 %.',
    'ic_assurance': 'Les quantiles -1,96 et 1,96 délimitent 95 % de l’aire. La précision s’améliore quand la taille de l’échantillon augmente.',
    'variance_finance': 'Les quantiles ne sont pas symétriques, donc l’intervalle ne l’est pas non plus. La volatilité annualisée reste incertaine : 20,92 à 27,64 %.',
    'variance_assurance': 'Avec 25 observations, l’intervalle de l’écart-type (62 à 111) est large : il faut plus de données avant de tarifer.',
}


def finir(nom):
    """Ajoute l'interprétation sous la figure, enregistre et affiche."""
    texte = INTERPRETATIONS[nom]
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
    plt.savefig(nom + ".png", dpi=150)
    plt.close()
    print(f"  Interprétation ({nom}) : {texte}")


def main():
    # 1. Estimation ponctuelle
    for nom, titre, d, u in (
        ("estimation_finance", "Rendements mensuels", [2, -1, 3, 0, 1, -2, 4, 1], "%"),
        ("estimation_assurance", "Coûts de sinistres", [200, 350, 250, 500, 300, 400], "milliers FCFA"),
    ):
        s = stdev(d)
        print(f"{nom}: moyenne={mean(d):.2f} var={s**2:.2f} s={s:.2f} SE={s / sqrt(len(d)):.3f}")
        barres(nom, titre, d, u)

    # 2. TCL
    print(f"TCL finance: P(moyenne<0)={norm.cdf(0, 0.08, 0.15):.4f}")
    densite("tcl_finance", "Moyenne sur 100 jours", norm(0.08, 0.15).pdf, -0.4, 0.56, lambda v: v <= 0, "%")
    print(f"TCL assurance: P(S>26 M)={norm.sf(26, 20, 4):.4f}")
    densite("tcl_assurance", "Charge totale S", norm(20, 4).pdf, 6, 34, lambda v: v >= 26, "millions FCFA")

    # 3. Intervalle de confiance de la moyenne
    bas, haut = ic_student(1.2, 3, 36)
    print(f"IC finance (Student): [{bas:.3f} ; {haut:.3f}] %")
    densite("ic_finance", "Student, 35 ddl : 95 % central", t(35).pdf, -4, 4,
            lambda v: abs(v) <= t.ppf(0.975, 35), "t")
    bas, haut = ic_normal(450_000, 120_000, 100)
    n_min = (norm.ppf(0.975) * 120_000 / 15_000) ** 2
    print(f"IC assurance (normal): [{bas:,.0f} ; {haut:,.0f}] FCFA, n minimal={int(n_min) + 1}")
    densite("ic_assurance", "Normale : 95 % central", norm.pdf, -4, 4, lambda v: abs(v) <= 1.96, "z")

    # 4. Intervalle de confiance de la variance
    for nom, s, n, u in (("variance_finance", 1.5, 101, "%"), ("variance_assurance", 80, 25, "milliers FCFA")):
        lo, hi = ic_variance(s, n)
        print(f"{nom}: var [{lo:.3f} ; {hi:.3f}]  écart-type [{sqrt(lo):.3f} ; {sqrt(hi):.3f}] {u}")
        if n == 101:
            print(f"  volatilité annualisée [{sqrt(lo * 252):.2f} ; {sqrt(hi * 252):.2f}] %")
        d = chi2(n - 1)
        a, b = d.ppf(0.025), d.ppf(0.975)
        densite(nom, f"Khi-deux, {n - 1} ddl : 95 % central", d.pdf, d.ppf(0.0005), d.ppf(0.9995),
                lambda v: a <= v <= b, "valeur du Khi-deux")


if __name__ == "__main__":
    main()