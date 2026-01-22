import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

# 1. Load Data
df = pd.read_csv(r'C:\Users\mayan\Downloads\preprocessed_student_lifestyle_dataset.csv')

# 2. Prepare Data
X = df.drop("Stress_Level", axis=1)
y = df["Stress_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# 3. LINEAR REGRESSION PIPELINE (CGPA)
# -------------------------------
numeric_features = [
    "Sleep_Hours_Per_Day",
    "Physical_Activity_Hours_Per_Day",
    "Social_Hours_Per_Day",
    "Study_Hours_Per_Day"
]

cgpa_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

cgpa_pipeline.fit(
    X_train[numeric_features],
    df.loc[X_train.index, "CGPA"]
)

# -------------------------------
# 4. RANDOM FOREST PIPELINE (STRESS)
# -------------------------------
categorical_features = ["CGPA_Category"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)

stress_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

stress_pipeline.fit(X_train, y_train)

# -------------------------------
# 5. SAVE PIPELINES (MLOps STEP)
# -------------------------------
artifacts = {
    "cgpa_pipeline": cgpa_pipeline,
    "stress_pipeline": stress_pipeline
}

joblib.dump(artifacts, "student_pipelines.pkl")
print("Pipelines saved to 'student_pipelines.pkl'")
