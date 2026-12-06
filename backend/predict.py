import joblib

model = joblib.load("model/student_model.pkl")

def predict_result(study, mock, revision):

    prediction = model.predict([[study, mock, revision]])

    if prediction[0] == 1:
        return "High chance of UPSC success"
    else:
        return "Needs more preparation"