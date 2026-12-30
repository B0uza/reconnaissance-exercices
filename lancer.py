"""Entraîne la référence et le réseau, puis note l'essai dans resultats/essais.csv.

Exemples :
    python lancer.py --nom base
    python lancer.py --nom sans_c1 --sans-c1
    python lancer.py --nom base --graine 1
"""
import argparse
import os
import pickle
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from donnees import charger_fenetres, normaliser, separer_personnes, statistiques
from entrainement import APPAREIL, entrainer
from modele import Fenetres, creer_modele


def resumer(X):
    """Quelques statistiques par capteur, pour la random forest."""
    return np.concatenate([X.mean(2), X.std(2), X.min(2), X.max(2), np.abs(np.diff(X, axis=2)).mean(2)], axis=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default="base")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--graine", type=int, default=0, help="change l'initialisation du réseau, pas les personnes")
    p.add_argument("--sans-c1", action="store_true", help="retire le capteur capacitif")
    args = p.parse_args()

    os.makedirs("resultats", exist_ok=True)
    print("Calcul sur :", APPAREIL)

    X, y, sujets, classes = charger_fenetres()
    if args.sans_c1:
        X = X[:, :6]
    train, val, _ = separer_personnes(sujets)
    moyenne, ecart = statistiques(X[train])
    Xn = normaliser(X, moyenne, ecart)
    print("Fenêtres :", train.sum(), "entraînement,", val.sum(), "validation")

    foret = RandomForestClassifier(200, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    foret.fit(resumer(Xn[train]), y[train])
    f1_foret = f1_score(y[val], foret.predict(resumer(Xn[val])), average="macro")
    print(f"Random forest : macro-F1 validation {f1_foret:.3f}")

    random.seed(args.graine); np.random.seed(args.graine); torch.manual_seed(args.graine)
    modele, historique, f1_reseau = entrainer(
        creer_modele(X.shape[1], len(classes)),
        DataLoader(Fenetres(Xn[train], y[train]), batch_size=128, shuffle=True),
        DataLoader(Fenetres(Xn[val], y[val]), batch_size=512),
        len(classes), epochs=args.epochs, lr=args.lr)
    print(f"Réseau : macro-F1 validation {f1_reseau:.3f}")

    torch.save({"poids": modele.state_dict(), "moyenne": torch.tensor(moyenne), "ecart": torch.tensor(ecart),
                "classes": classes, "n_capteurs": X.shape[1]}, f"resultats/modele_{args.nom}.pt")
    with open(f"resultats/foret_{args.nom}.pkl", "wb") as f:
        pickle.dump(foret, f)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot([h[0] for h in historique]); axes[0].set_title("Erreur d'entraînement")
    axes[1].plot([h[1] for h in historique], label="réseau")
    axes[1].axhline(f1_foret, ls="--", c="gray", label="random forest")
    axes[1].set_title("Macro-F1 en validation"); axes[1].legend()
    plt.tight_layout(); plt.savefig(f"resultats/courbes_{args.nom}.png", dpi=150)

    ligne = pd.DataFrame([{"essai": args.nom, "graine": args.graine, "lr": args.lr, "capteurs": X.shape[1],
                           "f1_foret_val": round(f1_foret, 3), "f1_reseau_val": round(f1_reseau, 3)}])
    journal = "resultats/essais.csv"
    ligne.to_csv(journal, mode="a", header=not os.path.exists(journal), index=False)
    print("Essai noté dans", journal)
