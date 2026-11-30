# Guide de soutenance — PaluScore

## 1. Problème étudié

PaluScore étudie, comme exercice de Machine Learning, la possibilité d’ordonner des enfants par score lorsque la capacité théorique de TDR est limitée. Le prototype n’est pas un outil de soin, ne diagnostique pas et ne recommande aucun traitement.

## 2. Objectifs

Le travail suit le parcours données, préparation, comparaison des modèles, évaluation par groupe, interprétation, sauvegarde d’un pipeline puis inférence et classement dans Streamlit. La démonstration prouve la chaîne logicielle; les résultats ne prouvent pas l’utilité sanitaire.

## 3. Données et provenance

Le scénario `data/synthetic/eips_inspired/scenarios/scenario_signal_faible_synthetic.csv` contient 4 000 lignes générées par le projet. Les marges publiées de l’EIPS 2020–2021 inspirent certaines distributions; elles ne sont pas des microdonnées. Les relations individuelles, les groupes, les individus et chaque résultat TDR sont simulés. Aucune donnée individuelle EIPS réelle n’est utilisée.

## 4. Construction et limites du signal

Le taux positif cible du générateur est 5,3 %. Le scénario faible applique une force 0,20 aux effets hypothétiques de la configuration : fièvre récente 0,45, âge supérieur ou égal à 36 mois 0,15 et utilisation de moustiquaire -0,20. Les effets ajoutés sur le log-odds sont donc environ +0,09, +0,03 et -0,04. Le générateur ajoute un bruit normal d’écart-type 0,35; ce bruit domine les effets injectés. La cible a donc un signal individuel faible, par construction. District et région structurent la couverture du TDR, mais ne reçoivent pas d’effet direct dans l’équation de génération de la cible.

## 5. Préparation et population évaluée

L’entraînement et le test sont faits uniquement parmi les lignes `tdr_performed == 1` dont `tdr_result` est observé. On obtient 3 115 lignes utilisables, dont 167 positives. Les 885 lignes non testées ont un résultat manquant. Le protocole ne peut donc rien conclure sur le rang des enfants non testés.

## 6. Variables retenues et fuites

Les neuf entrées effectivement apprises sont `age_months`, `recent_fever`, `bednet_available`, `bednet_use`, `age_group`, `sex`, `residence_type`, `region`, `district`. Le notebook exclut les IDs, la grappe, `tdr_result`, `tdr_performed`, `tdr_status` et `hemoglobin_status`. Les transformations numériques et catégorielles sont apprises dans le pipeline, au sein des plis d’apprentissage.

Âge exact et tranche d’âge sont redondants. Le district et la région sont aussi liés géographiquement. Ces relations peuvent partager ou diluer l’importance dans la forêt. Leur disponibilité et leur définition avant test devraient être validées par des utilisateurs et spécialistes avant toute analyse réelle.

## 7. Séparation et validation

Le jeu testé est séparé par `StratifiedGroupKFold` à cinq plis (graine 42). L’holdout comprend 626 lignes, 32 positives et 20 grappes; les 80 grappes restantes forment le train. La CV à cinq plis employée pour sélectionner le modèle est exécutée sur le train uniquement. Aucun score du test ne sert à choisir le modèle ou ses paramètres.

## 8. Modèles et choix du pipeline

Le notebook compare une référence `DummyClassifier(prior)`, une régression logistique, un arbre et une forêt aléatoire. Le critère préétabli est le Recall@10 % moyen en CV groupée, puis la Precision@10 % en départage. La forêt a été retenue sur ce critère, avec Recall@10 % CV 0,110 (écart-type 0,055). Le choix est celui du protocole, pas la preuve que la forêt est utile.

Sur le test, l’arbre affiche le meilleur Recall@10 % parmi les modèles comparés, mais changer de modèle à partir du test réutiliserait le holdout et biaiserait l’évaluation. Le notebook conserve donc le modèle sélectionné sur le train.

## 9. Résultats du test canonique

| Indicateur | Résultat |
|---|---:|
| Effectif / positifs | 626 / 32 (5,11 %) |
| Accuracy à 0,5 | 94,9 % |
| Matrice de confusion à 0,5 | TN 594, FP 0, FN 32, TP 0 |
| Precision / Recall / F1 à 0,5 | 0 / 0 / 0 |
| ROC-AUC | 0,492 |
| Average Precision | 0,050; prévalence 0,051 |
| Brier | 0,0499; référence prévalence constante 0,0485 |
| Precision@5 / Recall@5 | 0 / 0 (hasard attendu : 0,051 / 0,051) |
| Precision@10 / Recall@10 | 0,032 / 0,063 (hasard : 0,051 / 0,101) |
| Precision@20 / Recall@20 | 0,040 / 0,156 (hasard : 0,051 / 0,201) |

L’accuracy reflète surtout les 594 négatifs. À seuil 0,5, le modèle ne prédit aucun positif. Les résultats de classement ne dépassent pas la référence aléatoire; Brier est également moins bon que la constante de prévalence. Ces valeurs sont des résultats de simulation, pas des performances médicales.

## 10. Diagnostic complémentaire du déséquilibre

`src/synthetic/diagnostic_equilibrage.py` compare régression logistique et forêt avec `class_weight="balanced"`, en validation groupée sur les 80 grappes train uniquement. Il n’entraîne aucun modèle final, ne lit pas les colonnes de métriques test et ne modifie pas le pipeline retenu. Les résultats réexécutables sont dans `reports/synthetic/diagnostic_equilibrage_cv_train.json`.

| Modèle | Recall@10 % CV (moyenne ± écart-type) | AP moyenne | AUC moyenne | Brier moyen |
|---|---:|---:|---:|---:|
| Logistique non pondérée (notebook) | 0,104 ± 0,064 | 0,063 | 0,505 | — |
| Logistique équilibrée (diagnostic train) | 0,088 ± 0,063 | 0,064 | 0,503 | 0,241 |
| Forêt non pondérée (notebook) | 0,110 ± 0,055 | 0,062 | 0,513 | — |
| Forêt équilibrée (diagnostic train) | 0,096 ± 0,041 | 0,062 | 0,518 | 0,169 |
| Référence aléatoire en CV | 0,101 ± 0,001 | 0,054 | 0,500 | — |

La pondération ne montre pas d’amélioration robuste du rappel de classement, et pousse les probabilités loin de leur fréquence, avec un Brier élevé. Aucun modèle pondéré n’est retenu et le test final n’est pas consulté dans cette expérience.

## 11. Calibration

Le Brier mesure l’erreur quadratique des probabilités et se compare à la prévalence constante. Ici, cette référence obtient un Brier plus faible que la forêt. Cela n’établit pas une calibration exploitable. Le score Streamlit est la sortie brute de `predict_proba`; ce n’est pas une probabilité médicale calibrée.

## 12. Interprétabilité

Le graphique de l’application classe les importances d’impureté des variables transformées par la forêt. Cette mesure résume les divisions utilisées dans les arbres; elle est sensible aux variables catégorielles et aux prédicteurs redondants. Elle n’est ni une corrélation causale ni la contribution précise d’une variable pour un enfant. Aucune explication individuelle suffisamment fondée n’est fournie. SHAP n’est pas ajouté : le bénéfice d’une approximation locale ne justifierait pas sa complexité face à l’absence de signal fiable.

## 13. Pipeline sauvegardé et traçabilité

L’artefact `models/synthetic/paluscore_signal_faible.joblib` contient l’imputation, la standardisation, l’encodage et `RandomForestClassifier`. Le manifeste indique les paramètres, versions d’environnement du notebook, SHA-256 du modèle, des données, du notebook et des deux fichiers d’évaluation. La date d’entraînement n’est pas connue : elle reste `null`.

Au démarrage, `paluscore_experimental.py` vérifie les empreintes, la version compatible de scikit-learn, le schéma dans l’ordre exact, les classes, les paramètres et les fichiers d’évaluation. Il rejoue `predict_proba` sur le holdout (sans réentraînement) et compare les probabilités, les groupes d’ex æquo et les métriques au manifeste et au CSV. Une incohérence bloque la prédiction. Le cache Streamlit est invalidé si un composant du bundle change.

## 14. Prédiction et priorisation

La saisie individuelle ou le CSV passe par les mêmes validations et le même pipeline chargé. Le score est `predict_proba` de la classe 1. Le rang est trié par probabilité décroissante; l’identifiant interne départage les scores égaux de manière reproductible. Pour un lot, la capacité de 5 %, 10 % ou 20 % détermine `ceil(n × capacité)` observations et l’interface marque la position dans la sélection.

La capacité et le rang ne changent pas les métriques observées sur le holdout. Les nouveaux enfants n’ont pas de cible connue; l’application ne leur attribue aucune performance mesurée. Il s’agit uniquement d’une simulation de mécanisme.

## 15. Interface et exploitation des résultats

L’application affiche le type de modèle et son SHA, la disponibilité après validation du bundle, ROC-AUC, Average Precision, Brier et Recall@10 % comparé au hasard. Le formulaire accepte une ligne; l’import accepte jusqu’à 10 000 lignes et 5 Mio, refuse le lot entier si une ligne est invalide et précise les lignes concernées. Le tableau comprend l’identifiant, l’âge, le score, le rang et la position dans la capacité; l’export est un CSV. Les données de session ne sont pas persistées par l’application.

SQLite n’est pas ajouté : il n’y a pas de besoin d’historique pour démontrer l’inférence, et un stockage durable alourdirait la gestion de données sans avantage pour la mission.

## 16. Interprétation des limites

Les résultats faibles sont cohérents avec une cible rare, des effets programmés minuscules face au bruit simulé, la variabilité entre grappes et seulement 32 positifs dans le holdout. La sélection de résultats TDR est un biais de conception à étudier; seules les observations testées sont évaluées. Les groupes générés n’ont pas les poids, strates et probabilités de tirage de l’EIPS. Rien ne démontre une validité sur des patients, une généralisation géographique ou un bénéfice clinique.

## 17. Perspectives de recherche

L’étape scientifique suivante nécessite des microdonnées autorisées, un dictionnaire confirmé, une définition validée des informations disponibles avant TDR, l’analyse du mécanisme de test manquant, une méthode adaptée au plan d’enquête et une validation externe. Elle exige un protocole fixé à l’avance, un examen éthique et l’appui de spécialistes de santé publique et de biostatistique. Une nouvelle modélisation ne doit être entreprise qu’après ces étapes.

## 18. Démonstration reproductible au jury

1. Depuis la racine, activer l’environnement Python 3.12 et lancer `streamlit run app_experimental.py`.
2. Ouvrir l’expander « Modèle et résultats » : expliquer l’artefact chargé, la graine, la provenance synthétique, le SHA et les métriques sous le hasard.
3. Présenter le notebook `PALUSCORE_ANALYSE_COMPLETE.ipynb` : cible, filtre des tests observés, exclusions de fuite, split par grappes, CV et choix selon les plis train.
4. Montrer le pipeline `ColumnTransformer` + forêt et le manifeste de version; expliquer qu’il est chargé, pas entraîné à chaque saisie.
5. Saisir uniquement pour l’essai technique les valeurs fictives suivantes : identifiant `DEMO-001`, âge 24 mois, sexe féminin, milieu rural, région Kolda, district Kolda, fièvre récente 1, moustiquaire disponible 1 et utilisée 1. La tranche `age_group=24-35` est dérivée de l’âge.
6. Exécuter la prédiction. Lire le score comme une sortie de démonstration, puis montrer l’importance globale et préciser qu’elle n’explique pas causalement ce cas individuel.
7. Dans l’onglet CSV, présenter le gabarit vide, la sélection de capacité, le rang et l’export. Ne pas annoncer une sensibilité mesurée sur ces nouvelles entrées.
8. Conclure sur l’évaluation du holdout : la forêt retenue ne bat pas le hasard à 10 %; aucune conclusion médicale n’est possible.

## Reproduction technique

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app_experimental.py
python -m unittest discover -s tests -v
```

Reproduire l’analyse de pondération class_weight, train uniquement :

```bash
python src/synthetic/diagnostic_equilibrage.py
```
