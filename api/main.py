"""
API de prédiction de la fréquentation des musées de France.

Adresses :
  GET  /         : page d'accueil
  POST /predict  : estime les entrées annuelles d'un musée à partir de ses caractéristiques
  GET  /stats    : chiffres clés du jeu de données et performances du modèle

Lancement (depuis la racine du projet) :
  python -m uvicorn api.main:app --reload
"""
from pathlib import Path
from typing import Literal, get_args
import math

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# --- Chargement au démarrage (une seule fois, pas à chaque requête) ---------------------

# Racine du projet : ce fichier est dans api/, donc on remonte d'un dossier.
RACINE = Path(__file__).resolve().parent.parent

# Le modèle entraîné et la liste des colonnes qu'il attend (créés dans le notebook 04)
modele = joblib.load(RACINE / "models" / "modele_frequentation.joblib")
colonnes = joblib.load(RACINE / "models" / "colonnes.joblib")

# La table des musées : sert à /stats et à connaître les régions valides
musees = pd.read_parquet(RACINE / "data" / "processed" / "musees_modele_v2.parquet")
REGIONS = sorted(musees["Region"].dropna().unique())

# Erreur typique du modèle : exp(MAE) avec MAE = 1,08 (validation croisée, notebook 04),
# soit environ 2,9. Elle sert à construire la fourchette indicative.
FACTEUR_ERREUR = 2.9

# --- Description des données attendues ---------------------------------------------------

# Literal limite les valeurs autorisées : toute autre valeur est refusée avec un message clair.
CATEGORIES = Literal["rural", "site", "ecomusee", "litteraire", "maison_illustres",
                     "plein_air", "maison_musee", "architecture", "art_sacre",
                     "domaine_national", "jardin"]
DOMAINES = Literal["archeologie", "histoire", "beaux_arts", "nature", "technique",
                   "ethnologie", "art_moderne", "arts_decoratifs"]


class Musee(BaseModel):
    """Caractéristiques d'un musée. FastAPI vérifie automatiquement chaque champ."""
    region: str = Field(..., examples=["Occitanie"])
    latitude: float = Field(..., ge=-90, le=90, examples=[43.6])
    longitude: float = Field(..., ge=-180, le=180, examples=[1.44])
    population_commune: int = Field(..., gt=0, description="Habitants de la commune",
                                    examples=[480000])
    batiment_protege: bool = False
    espace_protege: bool = False
    appellation_tardive: bool = Field(
        False, description="Appellation Musée de France postérieure à la première vague de 2002-2003")
    domaine_renseigne: bool = True
    categories: list[CATEGORIES] = Field(default_factory=list)
    domaines: list[DOMAINES] = Field(default_factory=list)


def construire_ligne(m: Musee) -> pd.DataFrame:
    """Transforme la requête en une ligne de données, dans le format vu à l'entraînement."""
    valeurs = {
        "Region": m.region,
        "latitude": m.latitude,
        "longitude": m.longitude,
        # Le modèle a appris avec le LOGARITHME de la population
        "log_population_commune": math.log(m.population_commune),
        "batiment_protege": int(m.batiment_protege),
        "espace_protege": int(m.espace_protege),
        "appellation_tardive": int(m.appellation_tardive),
        "domaine_renseigne": int(m.domaine_renseigne),
    }
    # Une colonne 0/1 par étiquette et par domaine : 1 si le musée la porte, sinon 0
    for nom in get_args(CATEGORIES):
        valeurs[f"cat_{nom}"] = int(nom in m.categories)
    for nom in get_args(DOMAINES):
        valeurs[f"dom_{nom}"] = int(nom in m.domaines)

    # Les colonnes dans l'ordre exact attendu par le modèle
    ordre = colonnes["colonnes_texte"] + colonnes["colonnes_nombres"]
    return pd.DataFrame([valeurs])[ordre]


# --- Les adresses de l'API ---------------------------------------------------------------

app = FastAPI(title="Fréquentation des musées de France", version="0.1.0")


@app.get("/")
def accueil():
    """Page d'accueil : indique où trouver la documentation interactive."""
    return {"message": "API de prédiction de fréquentation. Documentation : /docs"}


@app.post("/predict")
def predict(m: Musee):
    """Estime les entrées annuelles (année de référence 2019) d'un musée."""
    # Sans cette vérification, une région mal écrite serait ignorée en silence par le modèle
    if m.region not in REGIONS:
        raise HTTPException(status_code=422,
                            detail=f"Région inconnue. Valeurs possibles : {REGIONS}")

    # Le modèle prédit le LOGARITHME des entrées : exp() le remet en nombre d'entrées.
    estimation = math.exp(float(modele.predict(construire_ligne(m))[0]))
    return {
        "entrees_estimees": round(estimation),
        "fourchette_indicative": {
            "bas": round(estimation / FACTEUR_ERREUR),
            "haut": round(estimation * FACTEUR_ERREUR),
        },
        "remarque": ("Estimation approximative : erreur typique d'un facteur 2,9. "
                     "La fourchette est indicative, ce n'est pas un intervalle de confiance."),
    }


@app.get("/stats")
def stats():
    """Chiffres clés du jeu de données et des performances du modèle."""
    return {
        "nb_musees": int(len(musees)),
        "mediane_entrees": float(musees["total_entrees"].median()),
        "mediane_entrees_par_region": (
            musees.groupby("Region")["total_entrees"].median().round().astype(int).to_dict()
        ),
        "performance_modele": {
            "R2_moyen_validation_croisee": 0.285,
            "R2_test_201_musees": 0.119,
            "erreur_typique": "facteur 2,9",
            "source": "notebooks/04_modele_v2.ipynb",
        },
    }