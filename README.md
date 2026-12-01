# Fréquentation des musées de France

Projet personnel de data science : estimer la fréquentation annuelle d'un musée de France à partir de ses caractéristiques, puis exposer le modèle par une API.

## Résumé

- **Question** : peut-on estimer les entrées annuelles d'un musée à partir de sa localisation, de son type, de sa protection patrimoniale et de la taille de sa commune ?
- **Résultat** : en partie. Le modèle retenu (régression linéaire Ridge) explique environ **29 %** de la variation de la fréquentation (R² moyen de 0,285 sur 50 évaluations croisées, entre 0,12 et 0,42 selon le tirage). Son erreur typique est d'un **facteur 2,9**, contre 3,4 à 3,7 pour une prédiction sans modèle.
- **Apport principal** : la population de la commune fait passer le R² d'environ 0,17-0,20 à 0,28-0,30 pour les trois modèles testés.
- **Limite principale** : les données ne décrivent ni la taille, ni la notoriété, ni les tarifs des musées. Le modèle donne un ordre de grandeur, pas une prévision précise.

## Données

| Source | Fichier | Contenu | Usage |
|---|---|---|---|
| [Fréquentation des Musées de France](https://www.data.gouv.fr/datasets/frequentation-des-musees-de-france-1) (data.gouv.fr) | `data/raw/ENTREES_ET_CATEGORIES_DE_PUBLIC.csv` | Entrées par musée et par année, 2014 à 2024 | Variable à prédire (entrées 2019) |
| [Musées de France, base Muséofile](https://www.data.gouv.fr/datasets/musees-de-france-base-museofile) (data.gouv.fr) | `data/raw/museofile.csv` | Catégorie, domaine, protection, coordonnées | Variables explicatives |
| [Populations légales 2019](https://www.insee.fr/fr/statistiques/6011070) (INSEE) | `data/raw/donnees_communes.csv` | Population municipale par commune | Variable explicative |

Les fichiers bruts ne sont pas dans le dépôt (dossier `data/raw/`, exclu par `.gitignore`) : il faut les télécharger depuis les pages ci-dessus. Les tables de travail (Parquet) sont en revanche dans `data/processed/`, ce qui permet de relancer les notebooks de modélisation et l'API sans retélécharger les données brutes.

## Méthode

1. **Exploration et nettoyage** (DuckDB, `notebooks/01_exploration.ipynb`)
   - Jointure des deux fichiers du ministère de la Culture sur l'identifiant Muséofile.
   - Année de référence **2019**, la dernière année normale avant la crise sanitaire (les entrées totales passent de 65,9 millions en 2019 à 23,8 millions en 2020).
   - Les musées à plusieurs sites et les lignes à zéro en double sont regroupés par somme.
   - Les lignes sans identifiant sont écartées, ainsi que les totaux à zéro (12 % des lignes de 2019, entre 9 et 15 % selon l'année) : on ne peut pas distinguer une fermeture, une absence de déclaration et une vraie absence de visiteurs.
   - Résultat : **1 002 musées**.
2. **Variables** (`notebooks/03_population.ipynb`)
   - Population de la commune (INSEE), en logarithme. Paris, Lyon et Marseille sont reconstituées en additionnant leurs arrondissements, car le fichier INSEE ne les donne que par arrondissement.
   - Région, latitude, longitude.
   - Protection du bâtiment et de l'espace (0/1).
   - Étiquettes de catégorie et domaines thématiques (une colonne 0/1 par étiquette).
   - « Appellation tardive » (0/1) : 94 % des musées ont obtenu l'appellation lors de la première vague de 2002-2003, donc une variable binaire reflète mieux les données qu'une ancienneté continue.
   - Variable à prédire : logarithme des entrées 2019, car l'écart entre un petit musée et le Louvre est énorme (minimum 16, médiane 12 030, maximum 9,5 millions).
3. **Modélisation** (scikit-learn, `notebooks/02_modele.ipynb` et `notebooks/04_modele_v2.ipynb`)
   - Modèle de référence (toujours la médiane), régression Ridge, forêt aléatoire, gradient boosting.
   - Comparaison par validation croisée sur 801 musées d'entraînement. Le jeu de test de 201 musées n'est utilisé qu'une fois, à la fin.
4. **API** (FastAPI, `api/main.py`) et **tests** (pytest, `tests/test_api.py`).

## Résultats

Validation croisée sur 801 musées (R², plus c'est haut mieux c'est) :

| Modèle | Sans population | Avec population |
|---|---|---|
| Régression linéaire (Ridge) | 0,202 | 0,298 |
| Forêt aléatoire | 0,180 | 0,291 |
| Gradient boosting | 0,171 | 0,278 |

Les trois modèles sont à égalité statistique (leurs écarts sont inférieurs à l'écart-type). La **régression linéaire** est retenue pour sa simplicité et sa stabilité.

Évaluation finale du modèle retenu :

| Évaluation | Modèle | Référence |
|---|---|---|
| Validation croisée répétée, 1 002 musées, 50 évaluations : erreur moyenne (en logarithme) | 1,08 | 1,31 |
| Même évaluation : R² moyen (min ; max) | 0,285 (0,119 ; 0,421) | -0,008 |
| Jeu de test, 201 musées : erreur moyenne | 1,08 | 1,22 |
| Jeu de test : R² | 0,119 | -0,006 |

Le R² du jeu de test se situe en bas de l'étendue de la validation croisée : ce découpage était défavorable. Les deux chiffres sont donnés ici.

## Limites

- **Variables manquantes** : surface, notoriété, tarifs, offre touristique de la commune.
- **Erreurs typiques** : le modèle surestime des musées aux entrées déclarées minuscules (de 36 à 462 par an) et sous-estime des musées de destination dans de petites communes (musée du Débarquement, Cité de la préhistoire) ainsi que le musée d'Orsay.
- **Zéros écartés** : leur origine n'est pas identifiable. Les colonnes « fermé » et « année de fermeture » du fichier se sont révélées peu fiables et ne sont pas utilisées.
- **Une seule année** (2019) : pas de dimension temporelle.
- **Deux musées sans population** (Mayotte, Saint-Pierre-et-Miquelon) : ces collectivités ne figurent pas dans le fichier INSEE utilisé. La valeur médiane est utilisée à la place.
- **Fourchette de l'API** : l'estimation est divisée et multipliée par 2,9. C'est une indication, pas un intervalle de confiance.

## Reproduire le projet

Testé sous Windows avec Python 3.15.2 (PowerShell).

```powershell
git clone https://github.com/silo350/musees-frequentation.git
cd musees-frequentation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Placer dans `data/raw/` les deux fichiers de data.gouv.fr (`ENTREES_ET_CATEGORIES_DE_PUBLIC.csv` et `museofile.csv`) ainsi que le fichier `donnees_communes.csv`, extrait de l'archive INSEE des populations légales 2019.
2. Exécuter les notebooks dans l'ordre : `01_exploration`, `02_modele`, `03_population`, `04_modele_v2`.
3. Lancer l'API : `python -m uvicorn api.main:app --reload`, puis ouvrir `http://127.0.0.1:8000/docs`.
4. Lancer les tests : `python -m pytest -v`.

## Structure du dépôt

```
api/main.py            API FastAPI (/predict, /stats)
data/processed/        tables de travail (Parquet)
models/                modèle entraîné et liste des colonnes
notebooks/             exploration, modèles, population, modèle final
tests/test_api.py      tests automatiques de l'API
requirements.txt       versions exactes des bibliothèques
```

## Exemple de requête

`POST /predict` avec le corps suivant :

```json
{
  "region": "Occitanie",
  "latitude": 43.6,
  "longitude": 1.44,
  "population_commune": 480000,
  "batiment_protege": true,
  "espace_protege": true,
  "domaines": ["beaux_arts", "histoire"]
}
```

## Pistes d'amélioration

- Ajouter des informations sur chaque musée (surface, tarifs) ou sur la fréquentation touristique de la commune.
- Utiliser plusieurs années plutôt qu'une seule.
- Ajouter un tableau de bord (Streamlit).