import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

data = pd.read_csv("dataset/student_data.csv")

X = data[['study_hours','mock_score','revision_hours']]

y = data['result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

joblib.dump(model,"model/student_model.pkl")

print("Model trained and saved successfully!")