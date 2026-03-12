"""
Train and save models for emotion detection from handwriting.
This script trains models on the dataset and saves them for use in the web app.
"""

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from train import DEFAULT_FEATURES, _demo_dataframe, _resolve_feature_columns

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def train_and_save_models(df, feature_cols, n_estimators=100, test_size=0.2, random_state=42):
    """
    Train models for depression, anxiety, and stress, then save them.
    
    Returns:
        dict with model info (accuracy scores)
    """
    models = {}
    results = {}
    
    for target in ["depression", "anxiety", "stress"]:
        if target not in df.columns:
            print(f"Warning: {target} column not found, skipping...")
            continue
            
        X = df[feature_cols]
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train model
        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        clf.fit(X_train, y_train)
        
        # Evaluate
        y_pred = clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model
        model_path = MODELS_DIR / f"{target}_model.joblib"
        joblib.dump(clf, model_path)
        print(f"[OK] Trained {target} model - Accuracy: {accuracy:.3f} - Saved to {model_path}")
        
        models[target] = clf
        results[target] = {
            "accuracy": accuracy,
            "model_path": model_path
        }
    
    # Save feature columns info
    feature_info_path = MODELS_DIR / "feature_columns.txt"
    with open(feature_info_path, "w") as f:
        f.write("\n".join(feature_cols))
    print(f"[OK] Saved feature columns to {feature_info_path}")
    
    return models, results


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train emotion detection models")
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=None,
        help="Path to features CSV (if not provided, uses demo data)",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in RandomForest",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic demo data for training",
    )
    
    args = parser.parse_args()
    
    # Load data
    if args.demo or args.features_csv is None:
        print("Using synthetic demo data for training...")
        print("Note: For best results, train on real EMOTHAW dataset features.")
        df = _demo_dataframe(n_samples=1000, random_state=42)  # More samples for better training
    else:
        if not args.features_csv.exists():
            raise FileNotFoundError(f"Features file not found: {args.features_csv}")
        df = pd.read_csv(args.features_csv)
        print(f"Loaded data from {args.features_csv} - Shape: {df.shape}")
    
    # Resolve feature columns
    feature_cols = _resolve_feature_columns(df, None)
    print(f"Using features: {feature_cols}")
    
    # Train and save models
    print("\n" + "="*50)
    print("Training Models...")
    print("="*50)
    models, results = train_and_save_models(
        df, 
        feature_cols, 
        n_estimators=args.n_estimators,
        random_state=42
    )
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    for target, info in results.items():
        print(f"{target.capitalize()}: {info['accuracy']:.3f} accuracy")
    print(f"\nModels saved in: {MODELS_DIR}")


if __name__ == "__main__":
    main()

