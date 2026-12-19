# Diabetes Classification – Streamlit App

## Files
- `app.py` – Streamlit application using a Decision Tree Classifier.
- `requirements.txt` – Python packages required to run the app.
- `README.md` – Setup and usage instructions.

## Dataset
Upload `diabetes_classification_100_records.csv` from the file uploader in the app.
The CSV must contain these columns:

`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

`Outcome`: 0 = No Diabetes, 1 = Diabetes.

## Run locally
1. Keep the three project files in one folder.
2. Open Command Prompt or the VS Code terminal in that folder.
3. Install dependencies:

   `pip install -r requirements.txt`

4. Start the app:

   `streamlit run app.py`

5. Upload the CSV dataset in the browser.

## Note
This is for educational classroom practice only. It is not a medical diagnostic tool.
