import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

st.set_page_config(page_title="Diabetes Classification", page_icon="🩺", layout="wide")

st.title("🩺 Diabetes Classification using Decision Tree")
st.write("Upload the classroom dataset, train a Decision Tree model, and explore its predictions.")

st.warning(
    "Educational use only. This synthetic classroom dataset is not real patient data. "
    "Do not use this application for medical diagnosis or treatment decisions."
)

uploaded_file = st.file_uploader(
    "Upload diabetes_classification_100_records.csv", type=["csv"]
)

if uploaded_file is None:
    st.info("Upload the CSV dataset to begin.")
    st.markdown("**Required target column:** `Outcome` (0 = No Diabetes, 1 = Diabetes)")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()

required_columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.stop()

df = df[required_columns].copy()

if df.isnull().any().any():
    st.error("The dataset contains missing values. Please clean them before training.")
    st.stop()

if not set(df["Outcome"].unique()).issubset({0, 1}):
    st.error("Outcome must contain only 0 (No Diabetes) and 1 (Diabetes).")
    st.stop()

st.subheader("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Total records", len(df))
c2.metric("Features", len(required_columns) - 1)
c3.metric("Duplicate rows", int(df.duplicated().sum()))

with st.expander("View dataset"):
    st.dataframe(df, use_container_width=True)

with st.expander("Statistical summary"):
    st.dataframe(df.describe(), use_container_width=True)

st.subheader("2. Outcome Distribution")
counts = df["Outcome"].value_counts().sort_index()
st.bar_chart(pd.DataFrame({
    "Number of records": [counts.get(0, 0), counts.get(1, 0)]
}, index=["No Diabetes (0)", "Diabetes (1)"]))

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

if y.nunique() < 2:
    st.error("The Outcome column must contain both classes (0 and 1).")
    st.stop()

test_size = st.slider("Testing data percentage", min_value=10, max_value=40, value=20, step=5)
max_depth = st.slider("Decision Tree maximum depth", min_value=1, max_value=10, value=4)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100, random_state=42, stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100, random_state=42
    )

model = DecisionTreeClassifier(
    criterion="gini", max_depth=max_depth, random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("3. Model Performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2%}")
m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.2%}")
m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.2%}")

left, right = st.columns(2)
with left:
    st.markdown("**Confusion Matrix**")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, y_pred),
        display_labels=["No Diabetes", "Diabetes"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.markdown("**Classification Report**")
    report = classification_report(
        y_test, y_pred, target_names=["No Diabetes", "Diabetes"],
        output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.subheader("4. Decision Tree Visualization")
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No Diabetes", "Diabetes"],
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax
)
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Predict a New Record")
st.write("Enter the measurements below to get a model prediction.")
with st.form("prediction_form"):
    a, b, c = st.columns(3)
    with a:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("BloodPressure", min_value=0, max_value=200, value=70)
    with b:
        skin_thickness = st.number_input("SkinThickness", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Insulin", min_value=0, max_value=1000, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=28.0)
    with c:
        pedigree = st.number_input("DiabetesPedigreeFunction", min_value=0.0, max_value=3.0, value=0.4)
        age = st.number_input("Age", min_value=1, max_value=120, value=35)
    submitted = st.form_submit_button("Predict")

if submitted:
    new_record = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age
    }])
    prediction = int(model.predict(new_record)[0])
    probability = model.predict_proba(new_record)[0][prediction]
    if prediction == 1:
        st.error(f"Model prediction: Diabetes (class 1) — confidence {probability:.1%}")
    else:
        st.success(f"Model prediction: No Diabetes (class 0) — confidence {probability:.1%}")
    st.caption("This is a classroom model output, not a medical diagnosis.")

st.subheader("6. Actual vs Predicted Values")
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})
st.dataframe(comparison, use_container_width=True)
st.download_button(
    "Download prediction results as CSV",
    comparison.to_csv(index=True).encode("utf-8"),
    file_name="diabetes_predictions.csv",
    mime="text/csv"
)
