import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

import matplotlib.pyplot as plt

# ---------------------------------------------------
# PAGE TITLE
# ---------------------------------------------------
st.set_page_config(page_title="Insurance Prediction")

st.title("Insurance Charges Prediction using SVR")

st.write("Machine Learning Project using Support Vector Regression")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------
df = pd.read_csv("sv_regression/insurance.csv")

# ---------------------------------------------------
# SHOW DATASET
# ---------------------------------------------------
st.subheader("Insurance Dataset")

st.dataframe(df)

# ---------------------------------------------------
# DATASET INFORMATION
# ---------------------------------------------------
st.subheader("Dataset Shape")

st.write("Rows :", df.shape[0])

st.write("Columns :", df.shape[1])

# ---------------------------------------------------
# CHECK NULL VALUES
# ---------------------------------------------------
st.subheader("Missing Values")

st.write(df.isnull().sum())

# ---------------------------------------------------
# ENCODE CATEGORICAL COLUMNS
# ---------------------------------------------------
le = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

# ---------------------------------------------------
# SHOW ENCODED DATASET
# ---------------------------------------------------
st.subheader("Encoded Dataset")

st.dataframe(df.head())

# ---------------------------------------------------
# FEATURES AND TARGET
# ---------------------------------------------------
X = df.drop("charges", axis=1)

y = df["charges"]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------
sc_X = StandardScaler()

sc_y = StandardScaler()

X_train = sc_X.fit_transform(X_train)

X_test = sc_X.transform(X_test)

y_train = sc_y.fit_transform(
    y_train.values.reshape(-1, 1)
)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------
model = SVR(
    kernel='rbf',
    C=100,
    gamma=0.1,
    epsilon=0.1
)

model.fit(X_train, y_train.ravel())

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------
y_pred = model.predict(X_test)

# ---------------------------------------------------
# INVERSE TRANSFORM
# ---------------------------------------------------
y_pred = sc_y.inverse_transform(
    y_pred.reshape(-1, 1)
)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------
mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

# ---------------------------------------------------
# DISPLAY METRICS
# ---------------------------------------------------
st.subheader("Model Evaluation")

st.write("Mean Squared Error :", mse)

st.write("Mean Absolute Error :", mae)

st.write("R2 Score :", r2)

# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------
results = pd.DataFrame({
    "Actual Charges": y_test.values,
    "Predicted Charges": y_pred.flatten()
})

st.subheader("Actual vs Predicted")

st.dataframe(results.head(20))

# ---------------------------------------------------
# GRAPH
# ---------------------------------------------------
st.subheader("Actual vs Predicted Graph")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(y_test, y_pred)

ax.set_xlabel("Actual Charges")

ax.set_ylabel("Predicted Charges")

ax.set_title("Actual vs Predicted")

st.pyplot(fig)

# ---------------------------------------------------
# MANUAL PREDICTION
# ---------------------------------------------------
st.subheader("Predict Insurance Charges")

age = st.number_input(
    "Enter Age",
    min_value=1,
    max_value=100,
    value=25
)

sex = st.selectbox(
    "Select Gender",
    ["male", "female"]
)

bmi = st.number_input(
    "Enter BMI",
    min_value=10.0,
    max_value=60.0,
    value=25.0
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=0
)

smoker = st.selectbox(
    "Smoker",
    ["yes", "no"]
)

region = st.selectbox(
    "Region",
    [
        "southwest",
        "southeast",
        "northwest",
        "northeast"
    ]
)

# ---------------------------------------------------
# ENCODE INPUTS
# ---------------------------------------------------
sex_value = 1 if sex == "male" else 0

smoker_value = 1 if smoker == "yes" else 0

region_dict = {
    "northeast": 0,
    "northwest": 1,
    "southeast": 2,
    "southwest": 3
}

region_value = region_dict[region]

# ---------------------------------------------------
# PREDICT BUTTON
# ---------------------------------------------------
if st.button("Predict Insurance Charges"):

    input_data = np.array([[
        age,
        sex_value,
        bmi,
        children,
        smoker_value,
        region_value
    ]])

    # Scaling
    input_scaled = sc_X.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Reverse Scaling
    prediction = sc_y.inverse_transform(
        prediction.reshape(-1, 1)
    )

    st.success(
        f"Predicted Insurance Charges = ${prediction[0][0]:.2f}"
    )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.write("-----------------------------------")

st.write("SVR Regression Project Completed")
