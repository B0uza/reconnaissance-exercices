"""Jeu de données PyTorch et réseau à convolutions 1D."""
import torch
from torch import nn
from torch.utils.data import Dataset


class Fenetres(Dataset):
    """Sert les fenêtres une par une au DataLoader."""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    # À TOI (4). Combien d'exemples ? Et quel est l'exemple i (la fenêtre et son label) ?
    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i],self.y[i]


def creer_modele(n_capteurs, n_classes):
    """Trois blocs de convolutions 1D, puis une couche linéaire.

    Une convolution 1D fait glisser de petits filtres le long du temps : chacun
    apprend à repérer un motif, par exemple la descente d'un squat.
    """
    # À TOI (5). Construis dans l'ordre :
    #   bloc 1 : nn.Conv1d(n_capteurs, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2)
    #   bloc 2 : pareil, de 32 vers 64 filtres
    #   bloc 3 : pareil, de 64 vers 128 filtres, avec nn.AdaptiveAvgPool1d(1) à la place du MaxPool1d
    #   fin    : nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes)
    # À savoir expliquer : pourquoi pas de softmax à la fin ? (voir la documentation de nn.CrossEntropyLoss)
    return nn.Sequential(
        ...
    )
