"""Vérifie tes réponses aux parties « À TOI », sans télécharger les données.

    python verifier.py        (tout)
    python verifier.py 3      (seulement la partie 3)
"""
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def v1():
    from bases_pytorch import ajuster_droite
    x = torch.linspace(-1, 1, 100)
    a, b = ajuster_droite(x, 2 * x + 0.5)
    assert abs(a - 2) < 0.1 and abs(b - 0.5) < 0.1, f"a et b devraient valoir 2 et 0,5, pas {a:.2f} et {b:.2f}"


def v2():
    from donnees import separer_personnes
    sujets = np.repeat([str(i) for i in range(1, 11)], 5)
    masques = [np.asarray(m) for m in separer_personnes(sujets)]
    assert all(m.shape == sujets.shape and m.dtype == bool for m in masques), "il faut un vrai/faux par fenêtre"
    assert (sum(m.astype(int) for m in masques) == 1).all(), "chaque fenêtre doit être dans un seul groupe"
    assert [len(set(sujets[m])) for m in masques] == [6, 2, 2], "il faut 6, 2 et 2 personnes"


def v3():
    from donnees import statistiques
    X = np.random.default_rng(0).normal(5, 3, (50, 7, 80))
    m, e = statistiques(X)
    assert np.shape(m) == (1, 7, 1) and np.shape(e) == (1, 7, 1), "il faut une valeur par capteur, forme (1, 7, 1)"
    assert np.allclose(((X - m) / e).mean(axis=(0, 2)), 0) and np.allclose(((X - m) / e).std(axis=(0, 2)), 1)


def v4():
    from modele import Fenetres
    d = Fenetres(np.random.rand(10, 7, 80), np.arange(10))
    assert len(d) == 10, "len doit donner le nombre de fenêtres"
    x, y = d[3]
    assert x.shape == (7, 80) and y.item() == 3, "d[i] doit donner la fenêtre i et son label"


def v5():
    from modele import creer_modele
    m = creer_modele(7, 12)
    s = m(torch.randn(8, 7, 80))
    assert s.shape == (8, 12), f"la sortie doit avoir la forme (8, 12), pas {tuple(s.shape)}"
    assert not any(isinstance(c, nn.Softmax) for c in m.modules()), "pas de softmax : CrossEntropyLoss s'en charge"


def v6():
    from entrainement import APPAREIL, un_passage
    from torch.utils.data import TensorDataset
    torch.manual_seed(0)
    X = torch.randn(256, 4)
    dl = DataLoader(TensorDataset(X, (X[:, 0] > 0).long()), batch_size=32, shuffle=True)
    m = nn.Linear(4, 2).to(APPAREIL)
    o = torch.optim.AdamW(m.parameters(), lr=0.05)
    erreurs = [un_passage(m, dl, nn.CrossEntropyLoss(), o) for _ in range(15)]
    assert erreurs[-1] < erreurs[0] / 2, "l'erreur ne baisse pas : vérifie backward(), step() et zero_grad()"


if __name__ == "__main__":
    choix = sys.argv[1:] or list("123456")
    noms = {"1": "descente de gradient", "2": "séparer les personnes", "3": "normalisation",
            "4": "Dataset", "5": "modèle", "6": "boucle d'entraînement"}
    for n in choix:
        try:
            globals()["v" + n]()
            print(f"[OK]       {n}. {noms[n]}")
        except Exception as e:
            print(f"[À FAIRE]  {n}. {noms[n]} : {type(e).__name__} {str(e)[:160]}")
