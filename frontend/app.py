import streamlit as st
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns

API_URL = "http://127.0.0.1:5000"

FEATURES = [
    "Temperature", "Humidity", "PM2.5", "PM10", "NO2", "SO2", "CO",
    "Proximite_zones_industrielles", "Densite_population"
]

st.set_page_config(page_title="Projet 2 - Qualité de l'air", layout="wide")

page = st.sidebar.selectbox("Navigation", ["Accueil", "Apprentissage et comparaison", "Prédiction"])

st.title("Projet 2 — IA1 : Qualité de l’air (Classification & Prédiction)")

# -------------------------
# Accueil
# -------------------------
if page == "Accueil":
    st.subheader("Objectif")
    st.write(
        "Comparer plusieurs modèles de classification et permettre une prédiction en temps réel "
        "du niveau de qualité de l’air (Bonne, Modérée, Mauvaise, Dangereuse)."
    )

    st.subheader("Charger le dataset")
    uploaded = st.file_uploader("Choisir pollution.csv", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Aperçu:")
        st.dataframe(df.head())

# -------------------------
# Apprentissage + comparaison
# -------------------------
elif page == "Apprentissage et comparaison":
    st.subheader("Sélection des modèles à entraîner")
    options = ["knn", "decision_tree", "random_forest", "logistic_regression", "svm", "naive_bayes"]
    selected = st.multiselect("Choisir", options, default=["svm", "decision_tree", "naive_bayes"])

    if st.button("Lancer l'entraînement"):
        try:
            r = requests.post(f"{API_URL}/train", json={"models": selected}, timeout=300)
            data = r.json()
            if r.status_code != 200:
                st.error(data.get("error", "Erreur /train"))
            else:
                results = pd.DataFrame(data["results"])
                st.success("Entraînement terminé. Modèles sauvegardés dans backend/models/")
                st.dataframe(results[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro"]])

                # Graphique simple: accuracy
                st.subheader("Comparaison (Accuracy)")
                fig, ax = plt.subplots()
                ax.bar(results["model"], results["accuracy"])
                ax.set_xlabel("Modèles")
                ax.set_ylabel("Accuracy")
                st.pyplot(fig)

                # Matrice de confusion du meilleur
                st.subheader("Matrice de confusion (meilleur modèle)")
                best = data["results"][0]
                cm = best["confusion_matrix"]
                fig2, ax2 = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", ax=ax2)
                ax2.set_title(f"Matrice de confusion - {best['model']}")
                ax2.set_xlabel("Prédit")
                ax2.set_ylabel("Réel")
                st.pyplot(fig2)

        except Exception as e:
            st.error(f"Erreur : {e}")

    st.subheader("Modèles disponibles (déjà sauvegardés)")
    if st.button("Rafraîchir la liste"):
        try:
            r = requests.get(f"{API_URL}/models", timeout=30)
            st.write(r.json())
        except Exception as e:
            st.error(str(e))

# -------------------------
# Prédiction
# -------------------------
else:
    st.subheader("Choisir un modèle sauvegardé")
    try:
        r = requests.get(f"{API_URL}/models", timeout=30)
        models = r.json().get("models", [])
    except Exception:
        models = []

    model_name = st.selectbox("Modèle", models if models else ["(aucun modèle)"])

    st.subheader("Entrer les valeurs des capteurs")
    cols = st.columns(3)
    values = {}
    for i, col in enumerate(FEATURES):
        with cols[i % 3]:
            values[col] = st.number_input(col, value=0.0)

    if st.button("Prédire"):
        if "(aucun modèle)" in model_name:
            st.error("Aucun modèle disponible. Va d'abord entraîner un modèle.")
        else:
            payload = {"model": model_name, "features": values}
            try:
                r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
                data = r.json()
                if r.status_code != 200:
                    st.error(data.get("error", "Erreur /predict"))
                else:
                    st.success(f"Prédiction : {data['prediction_label']} (classe {data['prediction_class']})")
                    if data["probability"] is not None:
                        st.write(f"Probabilité : {data['probability']}")
            except Exception as e:
                st.error(str(e))
