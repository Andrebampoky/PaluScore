# Méthodologie des données synthétiques PaluScore

## Trois niveaux séparés

### A — Marges publiées EIPS

Dans `data/synthetic/eips_inspired/marginales/`, deux fichiers sont produits distinctement :

- `couverture_synthetique.csv` reprend des marges du Tableau 4.4 : classes d'âge, sexe, milieu, district et couverture TDR. Le résultat TDR reste manquant même pour les lignes testées, car le tableau de couverture ne fournit pas la liaison individuelle avec la table de prévalence.
- `resultats_tdr_synthetiques.csv` reprend les marges et taux publiés du Tableau 4.6; seuls les enfants de ces lignes synthétiques sont marqués comme testés.

Les caractéristiques sont tirées indépendamment lorsque la source ne donne pas leur distribution conjointe. La région est attachée au district selon la nomenclature publique; les taux de positivité sont simulés par district avec une loi de Bernoulli à la valeur de pourcentage publiée. Les taux réellement réalisés diffèrent donc des paramètres par variation aléatoire.

Les IDs utilisent exclusivement un préfixe `SYN-`. Ils sont créés pour les exercices techniques et n'ont aucune correspondance avec les identifiants EIPS. La divergence de dénominateur entre les tableaux 4.4 et 4.6 est conservée et documentée plutôt que « réparée » par une hypothèse.

### B — Scénarios pédagogiques hypothétiques

Le générateur crée quatre niveaux : `sans_signal`, `signal_faible`, `signal_modere`, `signal_marque`. L'issue des lignes testées est tirée d'une distribution logistique à prévalence moyenne calibrée. La fièvre récente, l'âge, l'utilisation de moustiquaire, le bruit et l'écart de sous-groupe sont des paramètres **hypothétiques**; leur relation à la cible n'est pas attribuée aux sources EIPS.

Les lignes non testées ont `tdr_result` manquant et `tdr_status=non_teste`. Les codes indéterminés sont une option technique de scénario (par défaut taux 0), non une statistique publiée. Les poids d'enquête ne sont jamais simulés.

### C — Fixtures techniques

`data/synthetic/eips_inspired/fixtures/fixture_technique_synthetic.csv` ne porte pas de noms ni de sémantique sanitaire. Il sert aux tests de lecture, valeurs manquantes, variables inconnues et groupes.

## Paramètres et provenance

`configs/simulation_eips.yaml` contient les valeurs publiques, leurs références de tableau, les nombres de lignes et graines, ainsi que les hypothèses du scénario. Chaque jeu produit inclut un fichier `.metadata.json` et un `_resume.json` avec provenance, graine, SHA-256, distributions et statut `synthetic_only=true`.

Les jeux A sont des **simulations de marges**, pas des microdonnées synthétiques conjointes représentatives. Les jeux B ne servent qu'à vérifier les mécanismes logiciels et l'enseignement d'algorithmes. Aucune mesure de modèle n'est une performance médicale ou une estimation de population.
