"""Teste le modèle sur un enregistrement de ton téléphone (accéléromètre exporté en CSV).

    python telephone.py mes_enregistrements/squat.csv --temps seconds_elapsed --xyz x y z

Le temps doit être en secondes. On garde 3 axes et on normalise chaque fenêtre séparément,
car les unités du téléphone ne sont pas celles de RecGym.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from donnees import DECALAGE, TAILLE, charger_fenetres, separer_personnes
from entrainement import APPAREIL, entrainer, predire
from modele import Fenetres, creer_modele

FICHIER = "resultats/modele_telephone.pt"


def normaliser_fenetre(F):
    return (F - F.mean(axis=2, keepdims=True)) / (F.std(axis=(1, 2), keepdims=True) + 1e-6)


def lire(chemin, col_temps, xyz, couper=2.0):
    """Ramène l'enregistrement à 20 mesures par seconde, retire 2 s au début et à la fin, découpe."""
    t = pd.read_csv(chemin).dropna(subset=[col_temps, *xyz]).sort_values(col_temps)
    temps = t[col_temps].to_numpy(float)
    temps = temps - temps[0]
    grille = np.arange(couper, temps[-1] - couper, 1 / 20)
    signal = np.stack([np.interp(grille, temps, t[c].to_numpy(float)) for c in xyz]).astype("float32")
    if signal.shape[1] < TAILLE:
        raise ValueError("Enregistrement trop court : il faut plus de 8 secondes.")
    return np.stack([signal[:, d:d + TAILLE] for d in range(0, signal.shape[1] - TAILLE + 1, DECALAGE)])


def modele_telephone():
    """Charge le modèle à 3 axes, ou l'entraîne la première fois."""
    if not os.path.exists(FICHIER):
        X, y, sujets, classes = charger_fenetres()
        train, val, _ = separer_personnes(sujets)
        Xa = normaliser_fenetre(X[:, :3])
        torch.manual_seed(0)
        modele, _, f1 = entrainer(creer_modele(3, len(classes)),
                                  DataLoader(Fenetres(Xa[train], y[train]), batch_size=128, shuffle=True),
                                  DataLoader(Fenetres(Xa[val], y[val]), batch_size=512), len(classes))
        print(f"Modèle à 3 axes : macro-F1 validation {f1:.3f}")
        os.makedirs("resultats", exist_ok=True)
        torch.save({"poids": modele.state_dict(), "classes": classes}, FICHIER)
    s = torch.load(FICHIER, map_location=APPAREIL)
    modele = creer_modele(3, len(s["classes"])).to(APPAREIL)
    modele.load_state_dict(s["poids"])
    return modele, s["classes"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fichier")
    p.add_argument("--temps", default="seconds_elapsed")
    p.add_argument("--xyz", nargs=3, default=["x", "y", "z"])
    a = p.parse_args()
    F = normaliser_fenetre(lire(a.fichier, a.temps, a.xyz))
    modele, classes = modele_telephone()
    pred = predire(modele, DataLoader(Fenetres(F, np.zeros(len(F))), batch_size=512))
    print(pd.Series([classes[i] for i in pred]).value_counts(normalize=True).round(2).to_string())
