import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ------------------ CONFIG ------------------
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="wide",
    page_icon="🧬"
)

st.title("🧬 Breast Cancer Prediction App")
st.markdown("Application locale Streamlit – Machine Learning")

# ------------------ SIDEBAR ------------------
st.sidebar.header("⚙️ Configuration")

dataset_option = st.sidebar.radio(
    "Dataset",
    ["Dataset par défaut", "Uploader un CSV"]
)

# ------------------ DATA LOADING ------------------
if dataset_option == "Uploader un CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()
else:
    df = pd.read_csv("breast_cancer/data.csv")

# Nettoyage
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# ------------------ TABS ------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Données",
    "⚙️ Modèle",
    "📈 Résultats",
    "🔮 Prédiction"
])

# ------------------ TAB 1 : DATA ------------------
with tab1:
    st.subheader("Aperçu du dataset")
    st.dataframe(df.head())

    st.subheader("Statistiques")
    st.write(df.describe())

    st.subheader("Distribution des classes")
    st.bar_chart(df["diagnosis"].value_counts())

# ------------------ TAB 2 : MODEL ------------------
with tab2:
    model_name = st.selectbox(
        "Choisir le modèle",
        ["SVM Linear", "SVM RBF", "Logistic Regression", "Random Forest"]
    )

    if model_name == "SVM RBF":
        C = st.slider("C", 0.1, 10.0, 1.0)
        gamma = st.selectbox("Gamma", ["scale", "auto"])
    elif model_name == "Random Forest":
        n_estimators = st.slider("Nombre d'arbres", 100, 1000, 300)

# ------------------ PREPROCESSING ------------------
X = df.drop(columns="diagnosis")
y = df["diagnosis"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

x_train, x_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------ MODEL TRAINING ------------------
if model_name == "SVM Linear":
    model = SVC(kernel="linear")
elif model_name == "SVM RBF":
    model = SVC(kernel="rbf", C=C, gamma=gamma)
elif model_name == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)
else:
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)

model.fit(x_train, y_train)

# ------------------ TAB 3 : RESULTS ------------------
with tab3:
    y_pred = model.predict(x_test)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2f}")
    col2.metric("Precision", f"{precision_score(y_test, y_pred):.2f}")
    col3.metric("Recall", f"{recall_score(y_test, y_pred):.2f}")
    col4.metric("F1 Score", f"{f1_score(y_test, y_pred):.2f}")

    results_df = pd.DataFrame({
        "Vrai": y_test,
        "Prédit": y_pred
    })

    st.subheader("Résultats")
    st.dataframe(results_df.head())

    fig = px.histogram(
        results_df,
        x="Prédit",
        color="Vrai",
        barmode="group",
        title="Distribution des prédictions"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "📥 Télécharger résultats CSV",
        results_df.to_csv(index=False),
        "results.csv"
    )

# ------------------ TAB 4 : REAL-TIME PRED ------------------
with tab4:
    st.subheader("Prédiction sur un nouveau cas")

    inputs = []
    for col in X.columns:
        val = st.number_input(col, value=0.0)
        inputs.append(val)

    if st.button("🔮 Prédire"):
        inputs_scaled = scaler.transform([inputs])
        pred = model.predict(inputs_scaled)[0]

        if pred == 1:
            st.error("⚠️ Tumeur Maligne")
        else:
            st.success("✅ Tumeur Bénigne")
