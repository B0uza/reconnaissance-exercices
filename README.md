# Reconnaissance d'exercices de musculation avec PyTorch

À partir d'un capteur de mouvement porté au poignet, un réseau de neurones peut-il deviner l'exercice d'une personne qu'il n'a jamais vue ?

> Projet en cours.

## Données

[RecGym](https://doi.org/10.24432/C5PW4K) : 10 volontaires, 5 séances chacun, 11 activités sportives et une classe de repos, 20 mesures par seconde. Seul le capteur du poignet est utilisé.

Bian, S. & Lukowicz, P. (2025). *RecGym: Gym Workouts Recognition Dataset with IMU and Capacitive Sensor* [Dataset]. UCI Machine Learning Repository. Licence CC BY 4.0.

## Méthode

- Fenêtres de 4 secondes, avec un recouvrement de moitié
- 6 personnes pour l'entraînement, 2 pour la validation, 2 pour le test : personne n'est dans deux groupes
- Référence : random forest sur des statistiques simples
- Modèle : réseau à convolutions 1D, écrit en PyTorch
- Mesure principale : macro-F1, pour que les activités rares comptent autant que les autres

## Résultats

À compléter : tableau de `resultats/test_final.csv` et matrice de confusion.

## Limites

À compléter : activités confondues, test sur un téléphone.

## Lancer le projet

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python explorer.py
python lancer.py --nom base
python test_final.py --nom base
```

Les données sont téléchargées au premier lancement.
