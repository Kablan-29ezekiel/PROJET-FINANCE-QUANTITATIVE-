"""Chapitre 2 : quatre lois, huit exercices (finance et assurance) et graphiques.

Auteur : KABLAN EZEKIEL
Installation : pip install matplotlib
"""
from math import comb, exp, factorial, log, pi, sqrt
from statistics import NormalDist

import textwrap

import matplotlib.pyplot as plt

PHI = NormalDist().cdf


def binom(k, n, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson(k, lam):
    return exp(-lam) * lam**k / factorial(k)


def lognorm_pdf(x, mu, s):
    return exp(-((log(x) - mu) ** 2) / (2 * s**2)) / (x * s * sqrt(2 * pi))


def figure_discrete(nom, titre, loi, kmax, zone):
    k = range(kmax + 1)
    plt.figure(figsize=(7, 4))
    plt.bar(k, [loi(i) for i in k], color=["orange" if zone(i) else "steelblue" for i in k])
    plt.title(titre); plt.xlabel("k"); plt.ylabel("P(X = k)")
    finir(nom)


def figure_continue(nom, titre, f, a, b, zone, unite):
    x = [a + (b - a) * i / 400 for i in range(401)]
    y = [f(v) for v in x]
    plt.figure(figsize=(7, 4))
    plt.plot(x, y, color="navy")
    plt.fill_between(x, y, where=[zone(v) for v in x], color="orange", alpha=0.6)
    plt.title(titre); plt.xlabel(unite); plt.ylabel("densité")
    finir(nom)


INTERPRETATIONS = {
    'binomiale_finance': 'Aucun ou un défaut est le plus probable. La zone orange (au moins 3 défauts) pèse 7,55 % : rare mais à provisionner.',
    'binomiale_assurance': 'La distribution est centrée sur 5 sinistres. Dépasser 8 sinistres reste possible, avec 5,79 % de probabilité.',
    'poisson_finance': 'Un mois sans saut est peu fréquent (13,53 %) : le risque de discontinuité des prix ne peut pas être ignoré.',
    'poisson_assurance': 'Les journées à 7 sinistres ou plus représentent 11,07 %, environ un jour sur neuf : les équipes doivent pouvoir absorber ces pics.',
    'normale_finance': 'La zone orange représente 40,13 % de l’aire : une perte mensuelle est fréquente malgré un rendement moyen positif.',
    'normale_assurance': 'La charge dépasse 240 millions dans 5,48 % des cas : des réserves égales à la moyenne seraient insuffisantes.',
    'lognormale_finance': 'La courbe est asymétrique à droite : la moyenne dépasse la médiane, et la probabilité de finir au-dessus de 100 000 est de 47,42 %.',
    'lognormale_assurance': 'Beaucoup de petits sinistres et quelques très gros : la longue queue tire la moyenne (609 260) au-dessus de la médiane (442 413).',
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
    # 1. Binomiale
    b = lambda k: binom(k, 20, 0.05)
    print("Binomiale finance   : P0={:.4f} P2={:.4f} P(X>=3)={:.4f}".format(b(0), b(2), 1 - b(0) - b(1) - b(2)))
    figure_discrete("binomiale_finance", "Défauts : B(20 ; 0,05), zone X >= 3", b, 8, lambda k: k >= 3)
    b = lambda k: binom(k, 50, 0.1)
    print("Binomiale assurance : P5={:.4f} P(X>8)={:.4f}".format(b(5), 1 - sum(map(b, range(9)))))
    figure_discrete("binomiale_assurance", "Sinistres : B(50 ; 0,1), zone X > 8", b, 15, lambda k: k > 8)

    # 2. Poisson
    q = lambda k: poisson(k, 2)
    print("Poisson finance     : P0={:.4f} P3={:.4f} P(N>=1)={:.4f}".format(q(0), q(3), 1 - q(0)))
    figure_discrete("poisson_finance", "Sauts de prix : P(2), zone N >= 1", q, 9, lambda k: k >= 1)
    q = lambda k: poisson(k, 4)
    print("Poisson assurance   : P2={:.4f} P(N<=2)={:.4f} P(N>=7)={:.4f}".format(
        q(2), sum(map(q, range(3))), 1 - sum(map(q, range(7)))))
    figure_discrete("poisson_assurance", "Sinistres par jour : P(4), zone N >= 7", q, 12, lambda k: k >= 7)

    # 3. Normale
    r = NormalDist(1, 4)
    print("Normale finance     : P(R<0)={:.4f} P(-3<=R<=5)={:.4f} VaR95={:,.0f} FCFA".format(
        r.cdf(0), r.cdf(5) - r.cdf(-3), -r.inv_cdf(0.05) / 100 * 10_000_000))
    figure_continue("normale_finance", "Rendement N(1 ; 4²), zone de perte", r.pdf, -12, 14, lambda v: v <= 0, "%")
    s = NormalDist(200, 25)
    print("Normale assurance   : P(S>240)={:.4f} q99={:.2f} millions".format(1 - s.cdf(240), s.inv_cdf(0.99)))
    figure_continue("normale_assurance", "Charge N(200 ; 25²), zone S > 240", s.pdf, 120, 280, lambda v: v >= 240, "millions FCFA")

    # 4. Log-normale
    print("Log-normale finance   : E={:,.0f} Me={:,.0f} P(S>100000)={:.4f}".format(
        exp(11.52), exp(11.5), 1 - PHI((log(100_000) - 11.5) / 0.2)))
    figure_continue("lognormale_finance", "Prix LN(11,5 ; 0,2²), zone S > 100 000",
                    lambda x: lognorm_pdf(x, 11.5, 0.2), 50_000, 180_000, lambda v: v >= 100_000, "FCFA")
    print("Log-normale assurance : E={:,.0f} Me={:,.0f} P(X>1e6)={:.4f}".format(
        exp(13.32), exp(13), 1 - PHI((log(1_000_000) - 13) / 0.8)))
    figure_continue("lognormale_assurance", "Coût LN(13 ; 0,8²), zone X > 1 000 000",
                    lambda x: lognorm_pdf(x, 13, 0.8), 1_000, 2_500_000, lambda v: v >= 1_000_000, "FCFA")
    print("8 graphiques enregistrés au format PNG.")


if __name__ == "__main__":
    main()