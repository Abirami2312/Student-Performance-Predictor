from pathlib import Path
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR.parent / "dataset" / "student_data.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

NUMERIC_FEATURES = [
    "age",
    "study_hours_per_day",
    "attendance",
    "previous_score",
    "mock_test_score",
    "assignment_completion",
]

CATEGORICAL_FEATURES = [
    "gender",
    "focus_level",
    "exam_type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "predicted_performance"


df = pd.read_csv(DATASET_PATH)
X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=250, random_state=42)),
    ]
)

model.fit(X, y)

with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"Model trained and saved to {MODEL_PATH}")
