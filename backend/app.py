from flask import Flask, request, jsonify
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_PATH = os.path.join(ROOT_DIR, "pollution.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURES = [
    "Temperature", "Humidity", "PM2.5", "PM10", "NO2", "SO2", "CO",
    "Proximite_zones_industrielles", "Densite_population"
]
TARGET = "Qualite_air"

LABELS = {0: "Bonne", 1: "Modérée", 2: "Mauvaise", 3: "Dangereuse"}


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def get_models_catalog():
    # Pipelines simples, comme en classe.
    # StandardScaler utile surtout pour SVM / KNN / LogisticRegression.
    return {
        "knn": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "logistic_regression": Pipeline([("scaler", StandardScaler()),
                                        ("model", LogisticRegression(max_iter=2000))]),
        "svm": Pipeline([("scaler", StandardScaler()),
                         ("model", SVC(kernel="rbf", probability=True, random_state=42))]),
        "naive_bayes": GaussianNB(),
    }


def model_path(model_name: str) -> str:
    return os.path.join(MODELS_DIR, f"{model_name}.pkl")


@app.get("/models")
def list_models():
    files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl")]
    names = [os.path.splitext(f)[0] for f in files]
    return jsonify({"models": sorted(names)})


@app.post("/train")
def train():
    payload = request.get_json(silent=True) or {}
    selected = payload.get("models")  # ex: ["svm","decision_tree"]

    catalog = get_models_catalog()

    if selected is None:
        selected = list(catalog.keys())
    else:
        selected = [m for m in selected if m in catalog]

    if not selected:
        return jsonify({"error": "Aucun modèle valide sélectionné."}), 400

    X, y = load_data()

    # split 70/30 (simple)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    results = []

    for name in selected:
        model = catalog[name]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        joblib.dump(model, model_path(name))

        results.append({
            "model": name,
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(prec), 4),
            "recall_macro": round(float(rec), 4),
            "f1_macro": round(float(f1), 4),
            "confusion_matrix": cm
        })

    results = sorted(results, key=lambda r: r["accuracy"], reverse=True)
    return jsonify({"trained": selected, "results": results})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}

    model_name = payload.get("model")
    features = payload.get("features")

    if not model_name:
        return jsonify({"error": "Champ 'model' manquant."}), 400
    if features is None or not isinstance(features, dict):
        return jsonify({"error": "Champ 'features' manquant ou invalide (dict requis)."}), 400

    path = model_path(model_name)
    if not os.path.exists(path):
        return jsonify({"error": f"Modèle '{model_name}' introuvable. Entraîne d'abord via /train."}), 404

    # vérifier toutes les colonnes
    missing = [c for c in FEATURES if c not in features]
    if missing:
        return jsonify({"error": f"Features manquantes: {missing}"}), 400

    model = joblib.load(path)
    X_one = pd.DataFrame([features], columns=FEATURES)

    pred_class = int(model.predict(X_one)[0])

    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X_one).max())

    return jsonify({
        "model": model_name,
        "prediction_class": pred_class,
        "prediction_label": LABELS.get(pred_class, str(pred_class)),
        "probability": None if proba is None else round(proba, 4)
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
