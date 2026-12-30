"""Score sur les 2 personnes de test. À lancer UNE SEULE FOIS, quand le modèle est choisi.

    python test_final.py --nom base
"""
import argparse
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from torch.utils.data import DataLoader

from donnees import charger_fenetres, normaliser, separer_personnes
from entrainement import APPAREIL, predire
from lancer import resumer
from modele import Fenetres, creer_modele

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nom", default="base")
    nom = p.parse_args().nom

    s = torch.load(f"resultats/modele_{nom}.pt", map_location=APPAREIL)
    X, y, sujets, classes = charger_fenetres()
    _, _, test = separer_personnes(sujets)
    Xt = normaliser(X[test][:, :s["n_capteurs"]], s["moyenne"].cpu().numpy(), s["ecart"].cpu().numpy())
    yt = y[test]

    modele = creer_modele(s["n_capteurs"], len(classes)).to(APPAREIL)
    modele.load_state_dict(s["poids"])
    pred = predire(modele, DataLoader(Fenetres(Xt, yt), batch_size=512))
    with open(f"resultats/foret_{nom}.pkl", "rb") as f:
        pred_foret = pickle.load(f).predict(resumer(Xt))

    tableau = pd.DataFrame({
        "macro_f1": [f1_score(yt, q, average="macro") for q in (pred_foret, pred)],
        "exactitude": [accuracy_score(yt, q) for q in (pred_foret, pred)],
    }, index=["Random forest", "Réseau PyTorch"]).round(3)
    print(f"{len(yt)} fenêtres de test\n{tableau}")
    tableau.to_csv("resultats/test_final.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(yt, pred, labels=range(len(classes)), display_labels=classes,
                                            normalize="true", values_format=".2f", xticks_rotation=60, ax=ax, colorbar=False)
    plt.tight_layout(); plt.savefig("resultats/confusion.png", dpi=150)
    print("Matrice de confusion : resultats/confusion.png")
