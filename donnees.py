"""Chargement de RecGym, découpage en fenêtres, séparation des personnes, normalisation."""
import glob
import os

import numpy as np
import pandas as pd

DOSSIER = "donnees"
CAPTEURS = ["A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "C_1"]
COLONNES = set(CAPTEURS) | {"Workout", "Position", "Session"}
TAILLE, DECALAGE = 80, 40  # 4 s et 2 s, à 20 mesures par seconde


def trouver_csv(dossier):
    """Renvoie le plus gros CSV qui contient les colonnes attendues, ou None."""
    fichiers = glob.glob(os.path.join(dossier, "**", "*.csv"), recursive=True)
    for f in sorted(fichiers, key=os.path.getsize, reverse=True):
        try:
            if COLONNES <= set(pd.read_csv(f, nrows=5).columns):
                return f
        except Exception:
            pass
    return None


def charger():
    """Lit RecGym. Télécharge le fichier depuis Kaggle s'il n'est pas dans donnees/."""
    os.makedirs(DOSSIER, exist_ok=True)
    chemin = trouver_csv(DOSSIER)
    if chemin is None:
        import kagglehub
        chemin = trouver_csv(kagglehub.dataset_download("zhaxidelebsz/10-gym-exercises-with-615-abstracted-features"))
    if chemin is None:
        raise FileNotFoundError("Aucun CSV avec les colonnes attendues.")
    df = pd.read_csv(chemin, dtype={c: "float32" for c in CAPTEURS}, keep_default_na=False)
    return df.rename(columns={"Object": "Subject"})


def decouper(table, classes, colonnes=CAPTEURS):
    """Découpe le signal en fenêtres. Chaque fenêtre : une personne, une séance, une activité."""
    numero = {nom: i for i, nom in enumerate(classes)}
    cles = table[["Subject", "Session", "Workout"]].astype(str)
    bloc = (cles != cles.shift()).any(axis=1).cumsum()
    fenetres, labels, sujets = [], [], []
    for _, morceau in table.groupby(bloc, sort=False):
        valeurs = morceau[colonnes].to_numpy("float32")
        for debut in range(0, len(valeurs) - TAILLE + 1, DECALAGE):
            fenetres.append(valeurs[debut:debut + TAILLE].T)  # (capteurs, temps)
            labels.append(numero[str(morceau["Workout"].iloc[0])])
            sujets.append(str(morceau["Subject"].iloc[0]))
    return np.stack(fenetres), np.array(labels), np.array(sujets)


def charger_fenetres(position="wrist"):
    """Renvoie X (fenêtres, capteurs, temps), y, sujets, classes. Garde une copie pour aller plus vite."""
    cache = os.path.join(DOSSIER, f"fenetres_{position}_{TAILLE}_{DECALAGE}.npz")
    if not os.path.exists(cache):
        df = charger()
        classes = sorted(df["Workout"].astype(str).unique())
        table = df[df["Position"].astype(str).str.lower().str.contains(position)].reset_index(drop=True)
        X, y, sujets = decouper(table, classes)
        np.savez(cache, X=X, y=y, sujets=sujets, classes=np.array(classes))
    d = np.load(cache)
    return d["X"], d["y"], d["sujets"], [str(c) for c in d["classes"]]


def separer_personnes(sujets, graine=0):
    """Renvoie trois masques : entraînement (6 personnes), validation (2), test (2).

    Une même personne ne doit jamais être dans deux groupes : sinon le modèle peut
    reconnaître sa façon de bouger au lieu de l'exercice, et le score est trompeur.
    """
    personnes = np.random.default_rng(graine).permutation(np.unique(sujets))
    p_train, p_val, p_test = personnes[:6], personnes[6:8], personnes[8:]
    # À TOI (2). Un masque est un tableau de vrai/faux. Indice : np.isin(sujets, liste)
    train =np.isin(sujets,p_train)
    val = np.isin(sujets,p_val)
    test = np.isin(sujets,p_test)
    return train, val, test


def statistiques(X_train):
    """Moyenne et écart-type de chaque capteur, calculés sur l'entraînement seulement."""
    # À TOI (3). X_train a la forme (fenêtres, capteurs, temps) et il faut UNE valeur par capteur.
    # Indice : axis=(0, 2) et keepdims=True
    moyenne = np.mean(X_train,axis=(0,2),keepdims=True)
    ecart = np.std(X_train,axis=(0,2),keepdims=True)
    return moyenne, ecart


def normaliser(X, moyenne, ecart):
    return (X - moyenne) / (ecart + 1e-6)
