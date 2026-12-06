from pathlib import Path
import pickle

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
FEATURE_COLUMNS = [
    "age",
    "gender",
    "study_hours_per_day",
    "attendance",
    "previous_score",
    "mock_test_score",
    "assignment_completion",
    "focus_level",
    "exam_type",
]

NUMERIC_FIELDS = [
    "age",
    "study_hours_per_day",
    "attendance",
    "previous_score",
    "mock_test_score",
    "assignment_completion",
]

CATEGORICAL_FIELDS = [
    "gender",
    "focus_level",
    "exam_type",
]

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)


def calculate_performance_score(data, confidence, performance):
    base_score = (
        min(data["study_hours_per_day"] / 8, 1) * 20
        + min(data["attendance"] / 100, 1) * 18
        + min(data["previous_score"] / 100, 1) * 18
        + min(data["mock_test_score"] / 100, 1) * 20
        + min(data["assignment_completion"] / 100, 1) * 16
    )

    focus_bonus = {"low": 2, "medium": 6, "high": 10}
    exam_bonus = {"upsc": 0, "banking": 1, "ssc": 2}
    class_bonus = {"Poor": 0, "Average": 5, "Good": 10, "Excellent": 15}

    score = (
        base_score
        + focus_bonus.get(data["focus_level"].lower(), 0)
        + exam_bonus.get(data["exam_type"].lower(), 0)
        + class_bonus.get(performance, 0)
        + confidence * 10
    )

    return round(min(score, 100), 1)


def get_weak_areas(data):
    weak_areas = []

    if data["study_hours_per_day"] < 4:
        weak_areas.append("Low study hours")
    if data["attendance"] < 75:
        weak_areas.append("Attendance consistency")
    if data["previous_score"] < 65:
        weak_areas.append("Previous academic foundation")
    if data["mock_test_score"] < 65:
        weak_areas.append("Mock test performance")
    if data["assignment_completion"] < 75:
        weak_areas.append("Assignment completion")
    if data["focus_level"].lower() == "low":
        weak_areas.append("Focus level")

    if not weak_areas:
        weak_areas.append("No major weak areas detected")

    return weak_areas


def get_study_tips(data):
    tips = []

    if data["study_hours_per_day"] < 4:
        tips.append("Increase focused study time by 1 to 2 hours daily.")
    if data["attendance"] < 75:
        tips.append("Improve attendance to stay aligned with the full syllabus coverage.")
    if data["previous_score"] < 65:
        tips.append("Strengthen fundamentals by revisiting weaker topics from previous tests.")
    if data["mock_test_score"] < 65:
        tips.append("Review mock mistakes carefully and practice more exam-style questions.")
    if data["assignment_completion"] < 75:
        tips.append("Finish assignments on time to improve subject retention and discipline.")
    if data["focus_level"].lower() == "low":
        tips.append("Study in shorter distraction-free blocks and remove phone interruptions.")

    if not tips:
        tips.append("Maintain your current routine and keep tracking progress weekly.")

    return tips


def get_recommendation(performance, data):
    exam_type = data["exam_type"]

    if performance == "Excellent":
        return f"Excellent profile for {exam_type}. Maintain consistency and keep taking advanced mock tests."
    if performance == "Good":
        return f"Good progress for {exam_type}. Improve weaker areas to move into the Excellent range."
    if performance == "Average":
        return f"Average readiness for {exam_type}. The student needs stronger practice and more consistency."
    return f"Poor current readiness for {exam_type}. Immediate work is needed on basics, tests, and study discipline."


@app.route("/")
def home():
    return "Student Performance Predictor API is running!"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    print("Received data:", data)

    try:
        features = {}
        for column in NUMERIC_FIELDS:
            features[column] = float(data[column])
        for column in CATEGORICAL_FIELDS:
            features[column] = str(data[column]).strip()
    except KeyError as error:
        return jsonify({"error": f"Missing key: {error}"}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid input types provided"}), 400

    feature_frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    prediction = str(model.predict(feature_frame)[0])
    probabilities = model.predict_proba(feature_frame)[0]
    class_probabilities = dict(zip(model.classes_, probabilities))
    confidence = float(class_probabilities.get(prediction, max(probabilities)))

    performance_score = calculate_performance_score(features, confidence, prediction)
    weak_areas = get_weak_areas(features)
    study_tips = get_study_tips(features)
    recommendation = get_recommendation(prediction, features)

    print("Predicted value:", prediction)
    print("Prediction confidence:", confidence)

    return jsonify(
        {
            "prediction": prediction,
            "performance_score": performance_score,
            "success_probability": round(confidence * 100, 1),
            "weak_areas": weak_areas,
            "study_tips": study_tips,
            "recommendation": recommendation,
            "probability": round(confidence, 2),
            "raw_prediction": prediction,
        }
    )


if __name__ == "__main__":
    from waitress import serve

    serve(app, host="0.0.0.0", port=5000)
