# Projet 2 — IA1 : Qualité de l’air  
## Classification et prédiction en temps réel

**Nom :** Chabi Mayas  
**École :** Institut Teccart  

---

## 1. Objectif du projet
L’objectif de ce projet est de comparer plusieurs algorithmes de classification afin de
prédire automatiquement le niveau de qualité de l’air (Bonne, Modérée, Mauvaise,
Dangereuse) à partir de données environnementales, puis de déployer une application
permettant une prédiction en temps réel via une architecture client–serveur.

---

## 2. Description des données
Le jeu de données utilisé contient des mesures environnementales telles que :
- Température
- Humidité
- Particules fines (PM2.5, PM10)
- Gaz polluants (CO, NO2, SO2)
- Proximité des zones industrielles
- Densité de population

La variable cible **Qualite_air** est une variable catégorielle codée sur quatre niveaux :
0 (Bonne), 1 (Modérée), 2 (Mauvaise), 3 (Dangereuse).

---

## 3. Modèles de classification testés
Les algorithmes suivants, vus en classe, ont été implémentés et comparés :
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Logistic Regression
- Support Vector Machine (SVM)
- Naive Bayes

Certains modèles (SVM, KNN, Logistic Regression) utilisent une normalisation
(StandardScaler) afin d’améliorer leurs performances.

---

## 4. Méthodologie
- Séparation des données en ensembles d’entraînement et de test (70 % / 30 %).
- Entraînement de chaque modèle sur l’ensemble d’entraînement.
- Évaluation des performances sur l’ensemble de test.
- Sauvegarde des modèles entraînés sous forme de fichiers `.pkl`.

---

## 5. Métriques d’évaluation
Les performances des modèles ont été évaluées à l’aide des métriques suivantes :
- Accuracy
- Précision (macro)
- Rappel (macro)
- F1-score (macro)
- Matrice de confusion

Ces métriques permettent de comparer les modèles de manière équitable, même en
présence de plusieurs classes.

---

## 6. Résultats et comparaison
Les résultats montrent que :
- Les modèles **Decision Tree** et **Naive Bayes** donnent de bons résultats sans
normalisation.
- Le modèle **SVM avec StandardScaler** obtient les meilleures performances globales
(accuracy et F1-score les plus élevés).
- La normalisation améliore significativement les modèles basés sur la distance.

---

## 7. Modèle retenu
Le modèle retenu pour la prédiction en temps réel est le **SVM avec StandardScaler**,
car il offre le meilleur compromis entre précision, rappel et stabilité des prédictions.

---

## 8. Application client–serveur
Une architecture client–serveur a été mise en place :
- **Backend (Flask)** : gestion de l’entraînement des modèles, des prédictions et du
stockage des modèles.
- **Frontend (Streamlit)** : interface interactive permettant de comparer les modèles
et d’effectuer des prédictions en temps réel à partir de nouvelles données.

---

## 9. Conclusion
Ce projet montre l’intérêt de l’apprentissage automatique pour l’analyse de la qualité de
l’air. La comparaison des modèles permet de choisir une solution adaptée et fiable.
L’application développée permet une utilisation concrète du modèle, avec une
prédiction en temps réel accessible à l’utilisateur.

---

## 10. Outils utilisés
- Python
- Pandas, NumPy
- Scikit-learn
- Flask
- Streamlit


https://github.com/chMayas/projet2-qualite-air-ia1
