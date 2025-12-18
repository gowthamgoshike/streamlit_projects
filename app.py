import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 1. Page Config
st.set_page_config(page_title="Housing AI", layout="wide")

st.title("🏡 Real-Time House Price Predictor")
st.markdown("This app trains a **Random Forest** model on the fly to predict housing prices in California.")

# 2. Load and Cache Data
# We use @st.cache_data so we don't re-download the dataset every time you click a button
@st.cache_data
def load_data():
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['PRICE'] = housing.target
    return df

with st.spinner("Loading Dataset..."):
    df = load_data()

# 3. Train Model 
# We use @st.cache_resource for models so we don't re-train on every interaction
@st.cache_resource
def train_model(data):
    X = data.drop('PRICE', axis=1)
    Y = data['PRICE']
    
    # Split data (80% train, 20% test)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    
    # Train the Random Forest
    model = RandomForestRegressor(n_estimators=50, max_depth=10)
    model.fit(X_train, Y_train)
    
    # Calculate accuracy
    score = r2_score(Y_test, model.predict(X_test))
    return model, score, X.columns

model, accuracy, feature_names = train_model(df)

# Display Model Accuracy
st.success(f"🤖 Model Trained Successfully! Accuracy (R² Score): {accuracy:.2%}")

# 4. User Inputs (The Frontend)
st.sidebar.header("Adjust House Features")

def user_input_features():
    inputs = {}
    for col in feature_names:
        # Create a slider for each feature, using the min and max from the actual data
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        mean_val = float(df[col].mean())
        
        inputs[col] = st.sidebar.slider(f"{col}", min_val, max_val, mean_val)
    return pd.DataFrame(inputs, index=[0])

# Capture the user's input live
input_df = user_input_features()

# 5. Prediction 
# Main Dashboard Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Your Input Parameters")
    st.dataframe(input_df)
    
    st.subheader("Prediction Result")
    # Run the prediction
    prediction = model.predict(input_df)
    
    # The dataset target is in $100,000s, so we multiply by 100k for realism
    real_price = prediction[0] * 100000
    
    st.metric(label="Estimated House Price", value=f"${real_price:,.2f}")

with col2:
    st.subheader("What drives the price?")
    # Explainability: Which features mattered most?
    importances = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=True)
    
    st.bar_chart(importances.set_index('Feature'))

# 6. Raw Data Option
with st.expander("See Raw Training Data"):
    st.dataframe(df.head(100))