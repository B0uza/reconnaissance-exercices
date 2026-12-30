"""Boucle d'entraînement et prédiction."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predire(modele, dl):
    modele.eval()  # désactive le dropout
    return np.concatenate([modele(xb.to(APPAREIL)).argmax(1).cpu().numpy() for xb, _ in dl])


def un_passage(modele, train_dl, critere, optimiseur):
    """Fait passer une fois toutes les données d'entraînement. Renvoie l'erreur moyenne."""
    modele.train()
    total = 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(APPAREIL), yb.to(APPAREIL)
        # À TOI (6). Les cinq étapes, comme dans bases_pytorch.py mais avec un optimiseur :
        #   1. remettre les gradients à zéro : optimiseur.zero_grad()
        #   2. calculer les prédictions du modèle
        #   3. erreur = critere(predictions, yb)
        #   4. calculer les gradients
        #   5. mettre à jour les poids : optimiseur.step()
        erreur = ...
        total += erreur.item() * len(xb)
    return total / len(train_dl.dataset)


def entrainer(modele, train_dl, val_dl, n_classes, epochs=30, lr=1e-3, patience=6):
    """Entraîne, garde le meilleur modèle en validation, s'arrête s'il ne progresse plus."""
    modele = modele.to(APPAREIL)
    # Une activité rare pèse plus lourd dans l'erreur.
    effectifs = torch.bincount(train_dl.dataset.y, minlength=n_classes).float().clamp(min=1)
    poids = (effectifs.sum() / effectifs).sqrt()
    critere = nn.CrossEntropyLoss(weight=(poids / poids.mean()).to(APPAREIL))
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=lr, weight_decay=1e-2)

    historique, meilleur, attente, sauvegarde = [], -1.0, 0, None
    for epoch in range(epochs):
        erreur = un_passage(modele, train_dl, critere, optimiseur)
        f1 = f1_score(val_dl.dataset.y.numpy(), predire(modele, val_dl), average="macro")
        historique.append((erreur, f1))
        print(f"epoch {epoch + 1:2d} | erreur {erreur:.3f} | macro-F1 validation {f1:.3f}")
        if f1 > meilleur:
            meilleur, attente = f1, 0
            sauvegarde = {k: v.detach().clone() for k, v in modele.state_dict().items()}
        else:
            attente += 1
            if attente == patience:
                break
    modele.load_state_dict(sauvegarde)
    return modele, historique, meilleur
