# PaluScore — démonstrateur expérimental

Prototype universitaire de priorisation expérimentale d’une file d’enfants lorsque la capacité de dépistage est limitée. Cette livraison inclut l’application Streamlit, le Random Forest sauvegardé, son manifeste vérifiable, le scénario synthétique, le notebook canonique et les rapports d’évaluation.

## Avertissement

Toutes les données d’application sont synthétiques et pédagogiques, inspirées de marges publiées EIPS 2020–2021. Il ne s’agit pas de microdonnées réelles. Le modèle n’est ni un outil de diagnostic ni un dispositif médical validé. Le test retenu ne montre pas de gain de classement par rapport au hasard à 5 %, 10 % ou 20 % de capacité. Ne pas utiliser les scores pour décider de soins.

## Lancement local

Python 3.12 est requis par le contrôle de compatibilité du bundle. Depuis ce dossier :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app_experimental.py
```

L’application vérifie les empreintes SHA-256 du modèle, du scénario, du notebook et des rapports, puis rejoue les prédictions du holdout sans réentraîner le modèle. Un contrôle incompatible désactive les prédictions avec un message explicite.

L’interface comprend cinq espaces : Vue d’ensemble, Calculer un score, File d’attente, Importer des données et Évaluation scientifique. Les scores de la session peuvent être comparés et la capacité simulée modifiée entre 5 %, 10 % et 20 %. La file vit uniquement en mémoire de la session et n’est pas persistée.

## Évaluation de référence

Holdout synthétique groupé : 626 observations testées, prévalence 5,11 %. ROC-AUC 0,492; Average Precision 0,050; Brier 0,050 contre 0,049 pour la référence constante; Recall@10 % 0,063 contre 0,101 au hasard; Precision@10 % 0,032 contre 0,051 au hasard. Au seuil 0,5, le rappel est nul. Voir `reports/synthetic/metriques_comparatives.csv`, `reports/synthetic/predictions_test_signal_faible.csv` et `docs/LIMITES_SCIENTIFIQUES.md`.

## Tests

Installer les dépendances de développement (incluant les dépendances de l’application et pytest) :

```bash
python -m pip install -r requirements-dev.txt
```

Exécuter les tests :

```bash
python -m pytest -q
python -m unittest discover -s tests -v
```

## Déploiement Streamlit Community Cloud

1. Créer un dépôt GitHub dédié et pousser le contenu de ce dossier à sa racine.
2. Dans Streamlit Community Cloud, choisir **Create app**, le dépôt, la branche et `app_experimental.py`.
3. Dans les paramètres avancés, sélectionner Python 3.12 puis déployer.
4. Ouvrir l’URL fournie et vérifier l’accueil, une saisie, l’import CSV et les avertissements.

Le dépôt doit inclure le modèle de 5,4 Mio et les fichiers de bundle. Aucune clé ni variable secrète n’est requise. La publication et l’URL restent à obtenir depuis le compte GitHub/Streamlit du propriétaire.

## Structure

- `app_experimental.py`, `paluscore_experimental.py` : interface et validation/inférence.
- `models/synthetic/` : pipeline canonique et manifeste.
- `data/synthetic/` : jeu source contrôlé par empreinte.
- `data/synthetic/exemple_import_paluscore.csv` : vingt lignes synthétiques pour la démonstration d’import.
- `PALUSCORE_ANALYSE_COMPLETE.ipynb` : notebook d’entraînement/évaluation de référence.
- `reports/synthetic/` : métriques, prédictions et diagnostic complémentaire.
- `docs/` : méthodologie, limites et soutien.
- `requirements-dev.txt` : dépendances supplémentaires pour les tests locaux; non nécessaire au déploiement.
