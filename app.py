# Application Streamlit : trouver le groupe d'un fromage a partir de ses valeurs nutritionnelles
# Lancement : streamlit run app.py
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).parent
MODELE = DOSSIER / "models" / "cheese_kmeans.joblib"

st.set_page_config(page_title="Classification de fromages", page_icon="🧀")
st.title("🧀 Classification de fromages")

if not MODELE.exists():
    st.error("Modele introuvable : executer d'abord l'etape 11.a du notebook.")
    st.stop()

# Chargement du modele et des donnees
modele = joblib.load(MODELE)
pipe, features, noms = modele["pipeline"], modele["features"], modele["labels"]
df = pd.read_json(DOSSIER / "data" / "cheese.json").set_index("Fromages")
clusters = pipe.predict(df[features])

st.write("Entrer les valeurs nutritionnelles d'un fromage pour trouver son groupe.")

# Formulaire : une case par variable, remplie avec la moyenne par defaut
with st.form("fromage"):
    colonnes = st.columns(3)
    valeurs = {}
    for i, variable in enumerate(features):
        valeurs[variable] = colonnes[i % 3].number_input(
            variable.capitalize(), min_value=0.0, value=round(float(df[variable].mean()), 1), step=1.0
        )
    valider = st.form_submit_button("Trouver le groupe")

if valider:
    nouveau = pd.DataFrame([valeurs])[features]
    cluster = int(pipe.predict(nouveau)[0])
    st.success(f"Resultat : {noms[cluster]} (cluster {cluster})")

    hors_limites = [v for v in features if not df[v].min() <= valeurs[v] <= df[v].max()]
    if hors_limites:
        st.warning("Valeurs jamais vues dans les donnees, resultat moins fiable : " + ", ".join(hors_limites))

    st.write("**Fromages du meme groupe :** " + ", ".join(df.index[clusters == cluster]))

    st.write("**Comparaison avec la moyenne du groupe**")
    st.dataframe(pd.DataFrame({
        "ce fromage": nouveau.iloc[0],
        "moyenne du groupe": df.loc[clusters == cluster, features].mean().round(1),
    }))
