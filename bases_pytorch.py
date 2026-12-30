"""Exercice d'échauffement : une descente de gradient écrite à la main.

Un tenseur est un tableau, comme en NumPy, mais PyTorch sait calculer les dérivées
des opérations faites dessus. C'est ce qui permet d'entraîner un réseau.
"""
import torch


def ajuster_droite(x, cible, pas=0.1, tours=200):
    """Cherche a et b pour que a * x + b colle aux points."""
    a = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    for _ in range(tours):
        # À TOI (1). L'erreur est la moyenne des écarts au carré.
        prediction = x*a+b
        erreur = ((prediction- cible) ** 2).mean()
        erreur.backward()  # calcule a.grad et b.grad
        with torch.no_grad():  # on ne veut pas dériver la mise à jour elle-même
            a -= pas*a.grad  # sens opposé au gradient, multiplié par le pas
            b -= pas*b.grad
            a.grad.zero_()
            b.grad.zero_()
    return a.item(), b.item()


if __name__ == "__main__":
    w = torch.tensor(3.0, requires_grad=True)
    (w ** 2).backward()
    print("dérivée de w² en 3 :", w.grad.item())

    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 100)
    print("a et b trouvés :", ajuster_droite(x, 2 * x + 0.5 + 0.05 * torch.randn(100)), "(attendu : 2 et 0,5)")
