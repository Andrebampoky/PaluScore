# Guide de démonstration PaluScore

## 1. Lancer et cadrer

Depuis ce dossier, activer l’environnement Python 3.12 et lancer `streamlit run app_experimental.py`. Présenter PaluScore comme un démonstrateur universitaire sur données synthétiques, sans usage clinique.

## 2. Expliquer le problème et la chaîne

Le prototype étudie le classement d’une file lorsque la capacité de dépistage est limitée. Montrer l’accueil, puis résumer le parcours : informations disponibles avant le TDR → validation → pipeline Random Forest sauvegardé → `predict_proba` → score et rang. Le modèle n’est jamais réentraîné pendant une prédiction.

## 3. Présenter le modèle et les résultats

Le panneau de résultats donne le modèle, les variables, sa version et le SHA-256. Les métriques sont calculées sur le holdout synthétique groupé : 626 observations, prévalence 5,11 %, ROC-AUC 0,492, Average Precision 0,050, Recall@10 % 0,063 contre 0,101 au hasard. Au seuil 0,5, il ne détecte aucun positif. Dire clairement que le modèle ne démontre pas de capacité de priorisation utile sur ce test.

## 4. Faire une prédiction individuelle

Dans « Saisie d’un enfant », entrer un identifiant interne fictif (aucun nom), compléter les variables et calculer le score. Expliquer que le score affiché vient de l’artefact chargé mais n’est pas une probabilité clinique validée.

## 5. Démontrer une file et la capacité

Dans « Importer un CSV », importer `data/synthetic/exemple_import_paluscore.csv` ou télécharger le modèle vide pour construire un autre fichier conforme avec identifiants fictifs. Choisir 5 %, 10 % ou 20 %; commenter le rang calculé à partir des probabilités et la sélection théorique correspondante. L’application refuse le fichier entier si des lignes sont invalides et permet l’export du classement.

## 6. Interpréter sans surinterpréter

Montrer l’importance globale des variables. Préciser qu’elle décrit l’usage des variables par les arbres et n’est ni une contribution individuelle, ni une preuve de causalité. Les métriques du holdout ne prédisent pas les performances sur les saisies de démonstration ni sur des enfants non testés.

## 7. Conclure

Présenter les résultats faibles comme un résultat scientifique utile : les données synthétiques actuelles ne justifient pas le déploiement opérationnel d’un outil de triage. Une validation future demanderait des données appropriées, un protocole clinique et statistique, et une validation externe. Consulter `docs/METHODOLOGIE_DONNEES_SYNTHETIQUES.md` et `docs/LIMITES_SCIENTIFIQUES.md` pour les détails.
