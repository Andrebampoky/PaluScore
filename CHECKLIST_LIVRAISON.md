# Checklist de livraison

## Vérifié dans le paquet

- [x] Point d’entrée `app_experimental.py` et module d’inférence inclus.
- [x] Pipeline canonique, manifeste, source synthétique, notebook et rapports inclus pour contrôle d’intégrité.
- [x] Dépendances runtime épinglées aux versions vérifiées sous Python 3.12.
- [x] Documentation sur les données, les limites, la démonstration et le déploiement incluse.
- [x] Aucun secret requis; `secrets.toml` ignoré par le Git local du paquet.
- [x] Les 12 tests applicatifs/inférence réussissent depuis le dossier de livraison (AppTest inclus : raccourci d’accueil, formulaire, navigation scientifique, import CSV).
- [x] CSV de démonstration synthétique de 20 lignes inclus.
- [x] Résultats du holdout reproduits sans modifier le modèle ni le jeu de test.

## À terminer par le propriétaire

- [ ] Exécuter les commandes du README sur une installation neuve ou dans le paquet remis.
- [ ] Créer/choisir le dépôt GitHub, y pousser le contenu de ce dossier et vérifier que le fichier joblib est inclus.
- [ ] Déployer sur Streamlit Community Cloud avec Python 3.12 et `app_experimental.py`.
- [ ] Vérifier l’URL publique, l’accueil, la saisie individuelle, l’import CSV et le téléchargement après déploiement.

La publication Cloud n’a pas été effectuée depuis cet environnement; aucune URL publique n’est revendiquée.
