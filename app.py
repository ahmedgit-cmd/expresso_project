import streamlit as st
import pandas as pd
import joblib

# 1️⃣ Charger le modèle
model = joblib.load("models/lgbm_model.joblib")

st.title("📱 Expresso Churn Prediction")

# 2️⃣ Charger le dataset pour connaître les colonnes
df = pd.read_csv("data/expresso_churn.csv")
feature_cols = [col for col in df.columns if col != "CHURN"]

# 3️⃣ Créer les champs de saisie dynamiquement
user_input = {}
for col in feature_cols:
    if df[col].dtype == 'object':
        # Pour les colonnes catégorielles, champ texte
        user_input[col] = st.text_input(col, value=str(df[col].mode()[0]))
    else:
        # Pour les colonnes numériques
        min_val = int(df[col].min()) if pd.api.types.is_integer_dtype(df[col]) else float(df[col].min())
        max_val = int(df[col].max()) if pd.api.types.is_integer_dtype(df[col]) else float(df[col].max())
        default_val = int(df[col].mean()) if pd.api.types.is_integer_dtype(df[col]) else float(df[col].mean())
        user_input[col] = st.number_input(col, min_value=min_val, max_value=max_val, value=default_val)

# 4️⃣ Bouton de prédiction
if st.button("Prédire le churn"):
    # Transformer les données en DataFrame
    input_df = pd.DataFrame([user_input])

    # Encoder les colonnes textuelles (simple conversion en string)
    for col in input_df.select_dtypes(include=['object']).columns:
        input_df[col] = input_df[col].astype(str)

    # Prédire
    prediction = model.predict(input_df)[0]

    # Afficher le résultat
    if prediction == 1:
        st.error("❌ Client va se désabonner")
    else:
        st.success("✅ Client fidèle")
