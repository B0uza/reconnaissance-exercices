"""Regarde les données et enregistre deux graphiques dans resultats/."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from donnees import charger

if __name__ == "__main__":
    os.makedirs("resultats", exist_ok=True)
    df = charger()
    print("Lignes et colonnes :", df.shape)
    for col in ("Subject", "Position", "Session", "Workout"):
        print(f"{col:9s}:", sorted(df[col].astype(str).unique()))

    df["Workout"].value_counts(normalize=True).plot.barh(title="Part de chaque activité")
    plt.tight_layout(); plt.savefig("resultats/repartition.png", dpi=150); plt.close()

    poignet = df[df["Position"].astype(str).str.lower().str.contains("wrist")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3), sharey=True)
    for ax, activite in zip(axes, ["Squat", "Running"]):
        extrait = poignet[poignet["Workout"] == activite].head(200)
        ax.plot(np.arange(len(extrait)) / 20, extrait[["A_x", "A_y", "A_z"]].to_numpy())
        ax.set(title=activite, xlabel="secondes")
    plt.tight_layout(); plt.savefig("resultats/signaux.png", dpi=150)
    print("Graphiques enregistrés dans resultats/")
