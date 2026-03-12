import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier


class AgenticMentalHealthClassifier:

    def __init__(self, feature_k=80):
        self.feature_k = feature_k
        self.models = {
            "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
            "SVC": SVC(kernel='rbf', probability=True, random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=5000),
            "XGBoost": XGBClassifier(eval_metric='logloss')
        }
        self.trained_pipelines = {}

    # ---------------------------
    # Agent 1: Data Validation
    # ---------------------------
    def validate_data(self, df):
        assert "class" in df.columns, "Target column missing!"
        assert df.isnull().sum().sum() == 0, "Missing values found!"
        print("Data validation passed.")

    # ---------------------------
    # Agent 2: Build Pipeline
    # ---------------------------
    def build_pipeline(self, model):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("feature_selection", SelectKBest(score_func=f_classif, k=self.feature_k)),
            ("classifier", model)
        ])

    # ---------------------------
    # Agent 3: 5-Fold CV Training
    # ---------------------------
    def cross_validate(self, X, y):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = {}

        for name, model in self.models.items():
            accuracies = []
            f1s = []

            for train_idx, test_idx in cv.split(X, y):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                pipeline = self.build_pipeline(model)
                pipeline.fit(X_train, y_train)

                preds = pipeline.predict(X_test)

                accuracies.append(accuracy_score(y_test, preds))
                f1s.append(f1_score(y_test, preds))

            results[name] = {
                "Mean Accuracy": np.mean(accuracies),
                "Std Accuracy": np.std(accuracies),
                "Mean F1": np.mean(f1s)
            }

            print(f"\n{name} Results:")
            print(results[name])

        return results

    # ---------------------------
    # Agent 4: Train Full Model
    # ---------------------------
    def train_final_models(self, X, y):
        for name, model in self.models.items():
            pipeline = self.build_pipeline(model)
            pipeline.fit(X, y)
            self.trained_pipelines[name] = pipeline

        print("\nAll models trained on full dataset.")

    # ---------------------------
    # Agent 5: Model Routing Logic
    # ---------------------------
    def predict_with_routing(self, sample):
        probabilities = {}

        for name, pipeline in self.trained_pipelines.items():
            prob = pipeline.predict_proba(sample)[0][1]
            probabilities[name] = prob

        # Choose highest confidence
        best_model = max(probabilities, key=probabilities.get)
        confidence = probabilities[best_model]

        # Self-verification threshold
        if confidence < 0.60:
            sorted_models = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
            best_model = sorted_models[1][0]
            confidence = sorted_models[1][1]

        prediction = 1 if confidence > 0.5 else 0

        return {
            "Selected Model": best_model,
            "Confidence": confidence,
            "Prediction": "Patient" if prediction == 1 else "Healthy"
        }
