"""Chapitre 1 - Statistique descriptive appliquée à la finance.

Auteur : KABLAN EZEKIEL
Exécution : python chapitre1_statistique_descriptive.py
Installation : pip install matplotlib
"""
import textwrap

import matplotlib.pyplot as plt
from math import log, prod, sqrt
from statistics import mean, median, stdev, variance

JOURS_PAR_AN = 252


def rendements_simples(prix):
    """R_t = P_t / P_(t-1) - 1"""
    return [p1 / p0 - 1 for p0, p1 in zip(prix, prix[1:])]


def rendements_log(prix):
    """r_t = ln(P_t / P_(t-1))"""
    return [log(p1 / p0) for p0, p1 in zip(prix, prix[1:])]


def rendement_cumule(rendements):
    return prod(1 + r for r in rendements) - 1


def moyenne_geometrique(rendements):
    return (1 + rendement_cumule(rendements)) ** (1 / len(rendements)) - 1


def quartiles(serie):
    """Retourne (Q1, Q2, Q3) : médianes des deux moitiés de la série triée.

    Q2 = médiane de toute la série
    m  = n // 2 (la valeur centrale est exclue des moitiés si n est impair)
    Q1 = médiane(x_(1), ..., x_(m))
    Q3 = médiane(x_(n-m+1), ..., x_(n))
    IQR = Q3 - Q1
    D'autres conventions (ex. Excel) peuvent donner des valeurs différentes.
    """
    s = sorted(serie)
    moitie = len(s) // 2
    return median(s[:moitie]), median(s), median(s[-moitie:])


def volatilite_annualisee(vol, periodes=JOURS_PAR_AN):
    """Suppose une variance constante et des rendements non corrélés."""
    return vol * sqrt(periodes)


def titre(texte):
    print(f"\n{texte}\n{'=' * len(texte)}")


INTERPRETATIONS = {
    'ex1': 'Trois rendements sur huit sont sous la moyenne de 1 %. L’écart-type de 2 % mesure une dispersion nettement plus grande que la moyenne.',
    'ex2': 'Deux hausses de 10 % et une baisse de 10 % ne donnent que 8,9 % de gain : les rendements se composent.',
    'ex3': 'Les rendements alternent autour d’une moyenne proche de zéro, avec deux jours de baisse. La dispersion domine la performance moyenne.',
    'ex4': 'Le cours alterne hausses et baisses et finit à +5,24 %, moins que la somme des rendements simples (6 %).',
}


def finir(nom):
    """Ajoute l'interprétation sous la figure, enregistre et affiche."""
    texte = INTERPRETATIONS[nom]
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.figtext(0.02, 0.02, textwrap.fill(texte, 90), fontsize=9)
    plt.savefig(nom + ".png", dpi=150)
    plt.close()
    print(f"  Interprétation ({nom}) : {texte}")


def exercice_4():
    titre("Exercice 4 - Analyse d'une action sur six mois")
    prix = [10000, 10500, 9975, 10773, 10342.08, 10962.60, 10524.10]
    R = rendements_simples(prix)
    q1, q2, q3 = quartiles(R)
    print(f"Cumulé = {rendement_cumule(R):.2%}  Arithmétique = {mean(R):.2%}  Géométrique = {moyenne_geometrique(R):.3%}")
    print(f"Q1 = {q1:.2%}  Médiane = {q2:.2%}  Q3 = {q3:.2%}  IQR = {100 * (q3 - q1):.2f} points")
    print(f"Volatilité mensuelle = {stdev(R):.2%}  annualisée = {volatilite_annualisee(stdev(R), 12):.2%}")


def graphiques():
    titre("Graphiques")
    for nom, t, y, barres in (
        ("ex1", "Exercice 1 : rendements (%)", [-2, -1, 0, 1, 1, 2, 3, 4], True),
        ("ex2", "Exercice 2 : cours (FCFA)", [100, 110, 99, 108.9], False),
        ("ex3", "Exercice 3 : rendements (%)", [-1, 1, 2, 0, -2, 1], True),
        ("ex4", "Exercice 4 : cours (FCFA)", [10000, 10500, 9975, 10773, 10342.08, 10962.6, 10524.1], False),
    ):
        plt.figure(figsize=(7, 4))
        if barres:
            plt.bar(range(1, len(y) + 1), y)
            plt.axhline(mean(y), color="orange", label="moyenne")
            plt.legend()
        else:
            plt.plot(y, marker="o")
        plt.title(t)
        finir(nom)


def cours():
    titre("1. Rappels de cours")
    print("""Rendement simple        R_t = (P_t - P_(t-1)) / P_(t-1)       [sans unité, en %]
Rendement logarithmique r_t = ln(P_t / P_(t-1))               [additif dans le temps]
Moyenne arithmétique    Rbar = somme(R_i) / n                 [% par période]
Moyenne géométrique     Rg = [produit(1 + R_i)]^(1/n) - 1     [% par période]
Variance d'échantillon  s² = somme((R_i - Rbar)²) / (n - 1)   [%²]
Écart-type              s = racine(s²)                        [%]
Écart interquartile     IQR = Q3 - Q1                         [points de %]
Volatilité annualisée   s_a = s_jour * racine(252)            [% par an]""")


def exercice_1():
    titre("2. Exercice 1 - Indicateurs d'un actif (données en %)")
    r = [-2, -1, 0, 1, 1, 2, 3, 4]
    q1, q2, q3 = quartiles(r)
    print(f"Rendements : {r}")
    print(f"Moyenne = {mean(r):.2f} %   Médiane = {q2:.2f} %")
    print(f"Variance = {variance(r):.2f} %²   Écart-type = {stdev(r):.2f} %")
    print(f"Q1 = {q1:.2f} %   Q3 = {q3:.2f} %   IQR = {q3 - q1:.2f} points")


def exercice_2():
    titre("3. Exercice 2 - Rendements simples et logarithmiques")
    prix = [100, 110, 99, 108.9]
    simples, logs = rendements_simples(prix), rendements_log(prix)
    print(f"Prix (FCFA) : {prix}")
    for t, (R, r) in enumerate(zip(simples, logs), 1):
        print(f"J{t} : simple = {R:+.2%}   log = {r:+.3%}")
    print(f"Rendement cumulé      = {rendement_cumule(simples):.2%}")
    print(f"Moyenne arithmétique  = {mean(simples):.3%}")
    print(f"Moyenne géométrique   = {moyenne_geometrique(simples):.2%}")


def exercice_3():
    titre("4. Exercice 3 - Volatilité d'un portefeuille (données en %)")
    r = [-1, 1, 2, 0, -2, 1]
    s = stdev(r)
    print(f"Rendements : {r}")
    print(f"Moyenne = {mean(r):.4f} %   Variance = {variance(r):.4f} %²")
    print(f"Volatilité quotidienne = {s:.3f} %")
    print(f"Volatilité annualisée  = {volatilite_annualisee(s):.2f} %")


def pieges():
    titre("5. Pièges à éviter")
    for p in (
        "Additionner des rendements simples successifs : ils se composent.",
        "Confondre variance (%²) et écart-type (%).",
        "Utiliser n au lieu de n - 1 pour la variance d'échantillon.",
        "Oublier de trier la série avant de calculer les quartiles.",
        "Annualiser sans vérifier la fréquence et l'autocorrélation.",
        "Assimiler volatilité et probabilité de perte.",
    ):
        print(f"- {p}")


def main():
    titre("Chapitre 1 - Statistique descriptive appliquée à la finance")
    for section in (cours, exercice_1, exercice_2, exercice_3, exercice_4, pieges, graphiques):
        section()


if __name__ == "__main__":
    main()