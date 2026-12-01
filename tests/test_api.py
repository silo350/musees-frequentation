"""Tester l'API de prédiction de fréquentation des musées."""
from fastapi.testclient import TestClient

from api.main import app

# TestClient fait tourner l'API "dans" le test : pas besoin de lancer uvicorn.
client = TestClient(app)

# Deux musées d'exemple, aux profils opposés
GRANDE_VILLE = {
    "region": "Occitanie", "latitude": 43.6, "longitude": 1.44,
    "population_commune": 480000,
    "batiment_protege": True, "espace_protege": True,
    "domaines": ["beaux_arts", "histoire"],
}
VILLAGE = {
    "region": "Occitanie", "latitude": 44.0, "longitude": 2.0,
    "population_commune": 800,
    "batiment_protege": False, "espace_protege": False,
    "categories": ["rural"],
}


def test_accueil():
    """La page d'accueil répond."""
    assert client.get("/").status_code == 200


def test_predict_renvoie_une_estimation_coherente():
    """L'estimation est positive et comprise dans sa fourchette."""
    reponse = client.post("/predict", json=GRANDE_VILLE)
    assert reponse.status_code == 200
    donnees = reponse.json()
    estimation = donnees["entrees_estimees"]
    assert estimation > 0
    assert donnees["fourchette_indicative"]["bas"] <= estimation <= donnees["fourchette_indicative"]["haut"]


def test_grande_ville_plus_visitee_que_village():
    """Contrôle de bon sens : un musée de grande ville protégé attire plus qu'un musée de village rural."""
    ville = client.post("/predict", json=GRANDE_VILLE).json()["entrees_estimees"]
    village = client.post("/predict", json=VILLAGE).json()["entrees_estimees"]
    assert ville > village


def test_region_inconnue_refusee():
    """Une région mal écrite est refusée au lieu d'être ignorée en silence."""
    musee = {**GRANDE_VILLE, "region": "Occitani"}
    assert client.post("/predict", json=musee).status_code == 422


def test_valeurs_invalides_refusees():
    """Une étiquette inconnue et une population nulle sont refusées."""
    assert client.post("/predict", json={**GRANDE_VILLE, "categories": ["inconnue"]}).status_code == 422
    assert client.post("/predict", json={**GRANDE_VILLE, "population_commune": 0}).status_code == 422


def test_stats():
    """/stats renvoie les chiffres clés."""
    donnees = client.get("/stats").json()
    assert donnees["nb_musees"] >= 900
    assert "Occitanie" in donnees["mediane_entrees_par_region"]