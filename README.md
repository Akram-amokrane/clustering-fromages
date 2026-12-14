
# AKRAM AMOKRANE LYN

# Clustering de fromages — IPSSI IA/ML


## Environnement

```bash
source .venv/bin/activate   # Python 3.12.16
```

Kernel Jupyter enregistré : **Python (fromages)** (`fromages-clustering`).

## Contenu

- `clustering_fromages.ipynb` — notebook des 11 étapes de l'exercice
- `app.py` — application Streamlit (étape 11)
- `data/cheese.json` — 29 fromages × 9 variables nutritionnelles
- `requirements.txt` — dépendances figées

## Librairies installées

pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, jupyter, ipykernel,
joblib (sauvegarde du modèle), fastapi + uvicorn et streamlit (étape 11 : mise en production).

## Lancer l'application

Exécuter d'abord l'étape 11.a du notebook (elle crée `models/cheese_kmeans.joblib`), puis :

```bash
streamlit run app.py
```
