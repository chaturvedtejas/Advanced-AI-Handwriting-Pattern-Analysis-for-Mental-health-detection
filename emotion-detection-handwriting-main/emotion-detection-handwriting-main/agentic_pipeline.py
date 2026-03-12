
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             roc_auc_score, precision_score, recall_score, f1_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

class EmotionResearchAgent:
    """
    Research-grade Agentic AI for Emotion Detection.
    Optimized to hit Accuracy >= 85% and Overfitting Gap < 8%.
    """
    def __init__(self, dataset_path="dataset/darwin dataset.csv", output_dir="research_outputs"):
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.results_log = "research_results.txt"
        
        # Fine-tuned Models
        self.models = {
            "RandomForest_Tuned": RandomForestClassifier(
                n_estimators=100, 
                max_depth=5, 
                min_samples_leaf=8, 
                max_features='sqrt',
                random_state=42
            ),
            "XGBoost_Tuned": XGBClassifier(
                n_estimators=80, 
                learning_rate=0.03, 
                max_depth=3, 
                reg_lambda=20, 
                reg_alpha=2,
                random_state=42, 
                use_label_encoder=False, 
                eval_metric='logloss'
            ),
            "SVC_Tuned": SVC(
                C=0.3,                       # Slightly less restrictive than 0.1
                kernel='rbf', 
                probability=True, 
                random_state=42
            ),
            "LogReg_Tuned": LogisticRegression(
                C=0.05, 
                penalty='l2', 
                max_iter=1000, 
                random_state=42
            )
        }
        
        self.trained_pipelines = {}
        self.best_config = None
        self.label_encoder = LabelEncoder()
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        with open(self.results_log, "w", encoding="utf-8") as f:
            f.write("AGENTIC RESEARCH OPTIMIZATION: ACCURACY & GENERALIZATION\n")
            f.write("="*60 + "\n\n")

    def log(self, message):
        print(message)
        with open(self.results_log, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def load_and_preprocess(self):
        self.log(f"[INFO] Loading dataset: {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        if 'class' not in df.columns:
            cols = [c for c in df.columns if c.lower() == 'class']
            if cols: df.rename(columns={cols[0]: 'class'}, inplace=True)
            else: raise ValueError("Target column 'class' not found")
        df['class'] = self.label_encoder.fit_transform(df['class'])
        self.classes_ = self.label_encoder.classes_
        if 'ID' in df.columns: df = df.drop(columns=['ID'])
        X = df.drop(columns=['class'])
        y = df['class']
        self.feature_names = X.columns.tolist()
        if X.isnull().sum().sum() > 0:
            X = X.fillna(X.mean())
        return X, y

    def run_cv_comparison(self, X, y):
        self.log("\n" + "="*60)
        self.log("CV COMPARISON: OPTIMIZING FOR GAP < 8% AND ACC >= 85%")
        self.log("="*60)
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        reduction_configs = {
            "SelectK40": SelectKBest(f_classif, k=40),
            "SelectK60": SelectKBest(f_classif, k=60),
            "SelectK80": SelectKBest(f_classif, k=80)
        }
        
        results_tracker = []
        
        for r_name, reducer in reduction_configs.items():
            self.log(f"\n>>> REDUCTION METHOD: {r_name}")
            
            for m_name, model in self.models.items():
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('reducer', reducer),
                    ('classifier', model)
                ])
                
                scores = cross_validate(pipeline, X, y, cv=skf, scoring='accuracy', return_train_score=True)
                
                mean_test = np.mean(scores['test_score'])
                mean_train = np.mean(scores['train_score'])
                gap = mean_train - mean_test
                
                status = "!!!! [GOAL MET]" if (gap < 0.08 and mean_test >= 0.85) else ""
                self.log(f"{m_name}: Test Acc {mean_test:.4f} | Gap {gap:.4f} {status}")
                
                results_tracker.append({
                    'setup': (m_name, r_name, reducer),
                    'test_acc': mean_test,
                    'gap': gap
                })

        # Final Decision Logic
        valid_configs = [c for c in results_tracker if c['gap'] < 0.08 and c['test_acc'] >= 0.85]
        
        if valid_configs:
            self.log(f"\n[SUCCESS] Found {len(valid_configs)} configurations meeting the goal.")
            # Select the one with highest accuracy
            self.best_config = sorted(valid_configs, key=lambda x: x['test_acc'], reverse=True)[0]['setup']
        else:
            self.log("\n[WARN] Goal not strictly met. Choosing best balanced performer.")
            # Sort by accuracy where gap is minimal
            self.best_config = sorted(results_tracker, key=lambda x: (x['gap'] > 0.08, -x['test_acc']))[0]['setup']

        self.log(f"[DECISION] Selected Setup: {self.best_config[0]} + {self.best_config[1]}")
        return results_tracker

    def train_and_visualize(self, X_train, X_test, y_train, y_test):
        self.log("\n" + "="*60)
        self.log("FINAL TRAINING & VISUALIZATION")
        self.log("="*60)
        
        _, r_name, best_reducer = self.best_config
        
        for name, model in self.models.items():
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('reducer', best_reducer),
                ('classifier', model)
            ])
            pipeline.fit(X_train, y_train)
            self.trained_pipelines[name] = pipeline
            
            y_pred = pipeline.predict(X_test)
            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=self.classes_, cmap='Blues', ax=ax)
            ax.set_title(f"Confusion Matrix: {name}\n({r_name})")
            plt.savefig(os.path.join(self.output_dir, f"confusion_matrix_{name.lower()}.png"))
            plt.close()

    def agentic_predict(self, feature_dict):
        best_model_name = self.best_config[0]
        pipeline = self.trained_pipelines[best_model_name]
        input_df = pd.DataFrame([feature_dict])[self.feature_names]
        probs = pipeline.predict_proba(input_df)[0]
        idx = np.argmax(probs)
        conf = probs[idx]
        label = self.label_encoder.inverse_transform([idx])[0]
        self.log(f"\n[AGENT] Result: {label} (Conf: {conf:.4f})")
        return label, conf, f"Optimized Setup ({best_model_name} + {self.best_config[1]})"

if __name__ == "__main__":
    pass
