# Sparkle Movie — Système de recommandation de films avec PySpark

Projet de recommandation personnalisée à grande échelle sur le dataset **MovieLens 32M** (`32 000 204` notes), réalisé en binôme avec **Apache Spark (PySpark / Spark MLlib)** et **Tableau Desktop**.

---

## 1. Contexte du projet

Une plateforme de streaming vidéo (**Sparkle Movie**) souhaite améliorer l'expérience de ses utilisateurs et la découverte de son catalogue en proposant à chaque spectateur une **liste personnalisée de films (Top-10)** à partir de ses notes passées.

Pour répondre à cette problématique sur un volume massif (`32M` d'interactions), le projet couvre l'ensemble du cycle Data & Machine Learning :

1. **Configuration d'un environnement distribué PySpark** adapté aux contraintes matérielles locales.
2. **Analyse exploratoire des données (EDA)** et visualisations complémentaires (**Python** + **Tableau Desktop**).
3. **Implémentation et comparaison rigoureuse de trois familles d'algorithmes** (+ une baseline de popularité) sur un protocole d'évaluation unifié.
4. **Validation qualitative** sur un utilisateur réel et sur **5 profils fictifs** (démarrage à froid).

---

## 2. Les données et leur analyse (MovieLens 32M)

Le projet s'appuie sur les deux tables brutes de **MovieLens 32M** (`data/ratings.csv` et `data/movies.csv`, non versionnées sur Git en raison de leur taille) :

| Fichier | Colonnes | Volume |
| :--- | :--- | :--- |
| `ratings.csv` | `userId`, `movieId`, `rating`, `timestamp` | **32 000 204** notes (`200 948` utilisateurs) |
| `movies.csv` | `movieId`, `title`, `genres` | **87 585** films (dont **84 432** notés) |

### Principaux enseignements de l'EDA (`notebooks/sparkle_eda.ipynb`)

- **Sparsité extrême (`99,81 %`) :** la matrice `utilisateurs × films` est presque entièrement vide, ce qui rend la recommandation difficile sans factorisation ou filtrage adapté.
- **Effet *Long Tail* marqué :** **`1 %` des films concentrent `54,8 %` des notes**. Les films très peu notés génèrent des vecteurs instables et dégradent la qualité des recommandations s'ils ne sont pas filtrés.
- **Biais de notation individuel :** certains spectateurs notent systématiquement haut, d'autres sévèrement — il est donc nécessaire de régulariser ou de centrer les notes par utilisateur.
- **Tendances cinéma :** les films les mieux notés sont identifiés via une **pondération bayésienne de type IMDb** (`m = 249`, `C = 3,540`) pour éviter le biais des films à 1 seule note `5★` ; les genres les plus populaires et leurs distributions sont analysés en Python puis explorés dans **Tableau Desktop**.

---

## 3. Les algorithmes utilisés et le protocole d'évaluation

### Protocole d'évaluation commun

Pour comparer équitablement toutes les approches sans fuite de données (*data leakage*), les modèles partagent exactement les mêmes règles :

- **Découpage Train / Test :** split aléatoire global **`80 % / 20 %`** (`seed = 42`).
- **Utilisateurs évalués (`eval_users`) :** échantillon de **`2,5 %`** des utilisateurs du jeu de test (`~5 072` à `5 091` profils).
- **Seuil commun de fiabilité (`MIN_VOTES = 100`) :** seuls les films ayant reçu au moins **`100` notes dans `train`** (`~11 169` à `11 208` films candidats) peuvent être recommandés.
- **Exclusion des films déjà vus :** aucun film déjà noté par l'utilisateur dans `train` n'est reproposé.
- **Métriques (`K = 10`, films pertinents = notes `≥ 4,0` dans `test`) :**
  - **RMSE** : erreur moyenne de prédiction de note sur 5 étoiles (applicable aux modèles collaboratifs ALS et KNN).
  - **Précision@10** : proportion des 10 films recommandés réellement aimés en test.
  - **Rappel@10** : proportion des films aimés en test retrouvés dans le Top-10.
  - **Couverture** : part du catalogue total de `train` (`~80 234` films distincts) recommandée au moins une fois.

### Approches implémentées (`notebooks/sparkle_modelisation.ipynb`)

1. **Baseline — Popularité (non personnalisé) :** recommande les films les plus notés dans `train` non encore vus par l'utilisateur.
2. **ALS — *Alternating Least Squares* (Spark MLlib) :** filtrage collaboratif par factorisation de matrice. Optimisation des hyperparamètres (`rank`, `regParam`, `maxIter`), comparaison face aux baselines de RMSE et étude de l'impact du seuil minimum de notes (`1`, `20`, `100`, `500`, `1 000`) avant entraînement final sur les films `≥ 100` notes.
3. **TF-IDF sur les genres + Similarité cosinus (Spark MLlib + NumPy) :** filtrage basé sur le contenu. Pipeline `F.split` → `CountVectorizer` → `IDF` → `Normalizer` (norme L2, `p = 2.0`), profil utilisateur normalisé sur les films aimés (`≥ 4,0` dans `train`), puis calcul matriciel par batchs NumPy avec départage stable par popularité `train` en cas d'égalité de score.
4. **KNN utilisateurs (matrices creuses SciPy) :** filtrage collaboratif par proximité utilisateurs. Centrage des notes par utilisateur, similarité cosinus (équivalente à Pearson), et prédiction pondérée à partir des `k = 10` voisins les plus proches (minimum 3 voisins par film).

### Synthèse des résultats comparatifs

| Modèle | RMSE (notes /5) | Précision@10 | Rappel@10 | Couverture catalogue | Démarrage à froid (*cold start*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularité (baseline)** | N/A | 12,00 % | 9,92 % | 0,08 % | Oui (non personnalisé) |
| **ALS brut (tous les films)** | — | 0,29 % | 0,47 % | 3,03 % | Non |
| **ALS final (`≥ 100` notes)** | **0,7628** | 7,48 % | 7,00 % | **4,06 %** | Non |
| **KNN utilisateurs (`k = 10`)** | 0,9216 | **13,24 %** | **13,42 %** | 1,87 % | Limité |
| **TF-IDF genres (`≥ 100`)** | N/A *(cosinus)* | 1,66 % | 1,33 % | 2,58 % | **Oui (dès 3 films aimés)** |

### Validation sur 5 profils fictifs (TF-IDF — *cold start*)

Testé sur 5 profils types de 3 films chacun (**Sci-Fi / Action**, **Famille / Animation**, **Crime / Thriller**, **Horreur / Suspense**, **Comédie Romantique**), TF-IDF génère instantanément des recommandations cohérentes (*Starship Troopers*, *Logan*, *Monsters, Inc.*, *The Godfather: Part II*, *Get Out*, *Amélie*), tout en mettant en évidence l'**effet bulle de filtre** lié aux égalités de scores sur 19 genres.

---

## 4. Structure du dépôt et exécution

```text
sparkle-movie/
├── data/                         # Placer ici ratings.csv et movies.csv (MovieLens 32M, ignorés par Git)
├── notebooks/
│   ├── sparkle_eda.ipynb         # Exploration, nettoyage, tendances, exports CSV pour Tableau Desktop
│   └── sparkle_modelisation.ipynb# Modélisation ALS, TF-IDF, KNN, évaluation commune & profils fictifs
├── visuals/                      # Graphiques générés par les notebooks (optionnel)
├── tableau/                      # Exports CSV et classeur Tableau Desktop (optionnel)
└── README.md
```

### Prérequis et lancement

1. **Télécharger MovieLens 32M** depuis [GroupLens](https://grouplens.org/datasets/movielens/) et copier `ratings.csv` et `movies.csv` dans `data/`.
2. **Installer les dépendances** dans un environnement Python 3.11 / Java 17 (ex. Conda) :
   ```bash
   conda create -n sparkle-movie python=3.11 -y
   conda activate sparkle-movie
   pip install pyspark numpy pandas matplotlib seaborn scipy jupyter
   ```
3. **Adapter la mémoire Spark selon votre machine** (cellule 1 des notebooks) :
   - PC **8 Go de RAM** : `spark.driver.memory = "3g"` et `spark.sql.shuffle.partitions = "8"`
   - PC **16 Go+ de RAM** (exécution complète ALS + KNN + TF-IDF) : `spark.driver.memory = "10g"` et `spark.sql.shuffle.partitions = "64"`
4. **Exécuter dans l'ordre :** `notebooks/sparkle_eda.ipynb`, puis `notebooks/sparkle_modelisation.ipynb`.

---

## 5. Conclusion et perspectives

Aucun algorithme ne l'emporte sur l'ensemble des critères à la fois :

- **KNN (`k = 10`)** offre la meilleure pertinence immédiate (**`13,24 %`** de Précision@10), au prix d'une couverture plus restreinte (**`1,87 %`**) et d'un coût mémoire élevé.
- **ALS (`≥ 100` notes)** réalise le meilleur équilibre global pour la production distribuée (**meilleur RMSE `0,7628`** et **meilleure couverture `4,06 %`**), à condition d'appliquer un seuil de votes minimum pour éviter le bruit des films rares (sans filtre, l'ALS brut chute à `0,29 %`).
- **TF-IDF (genres)** reste limité en précision pure (**`1,66 %`**) par ses 19 étiquettes de genres, mais surpasse KNN en couverture (**`2,58 %`**) et constitue la **seule approche immédiatement opérationnelle au démarrage à froid (*cold start*)**.
- **Popularité** démontre enfin pourquoi la précision seule est trompeuse : `12,00 %` de Précision@10 pour seulement **`0,08 %`** du catalogue couvert.

### Architecture cible recommandée pour Sparkle Movie

Pour un déploiement réel, la réponse optimale est un **système hybride** :
1. **À l'inscription (*cold start*) :** **TF-IDF** à partir de 3 films sélectionnés (+ Popularité de secours).
2. **Dès que l'historique grandit :** **ALS (`≥ 100`)** en moteur principal distribué sur Spark pour la scalabilité et la diversité, complété par **KNN** sur les recommandations locales de proximité.

### Pistes d'amélioration (V2)

- Enrichir les profils contenu (synopsis, réalisateurs, acteurs, tags) via des embeddings NLP pour dépasser les 19 genres.
- Pondérer le départage des ex-æquo TF-IDF par la **note bayésienne IMDb** afin de mieux refléter la qualité perçue.
- Mettre en place un **découpage temporel** puis un **A/B testing en ligne** (taux de clic, temps de visionnage) pour dépasser les limites inhérentes à l'évaluation offline.
