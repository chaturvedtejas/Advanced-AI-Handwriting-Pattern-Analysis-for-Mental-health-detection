import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DEFAULT_FEATURES = [
    "Air Time (seconds)",
    "Paper Time (seconds)",
    "Total Time (seconds)",
    "Number of on-paper strokes",
]

def train_and_evaluate_rf(df, target_column, features=None, n_estimators=10, test_size=0.2, random_state=42):
    """
    Trains and evaluates a Random Forest classifier for the given target variable.
    
    Parameters:
    - df: pandas DataFrame containing the data
    - target_column: string, name of the target variable (e.g., 'depression', 'stress', 'anxiety')
    - features: list of feature column names (optional; if None, uses default 4 features)
    - n_estimators: number of trees in the forest
    - test_size: proportion of data to use for testing
    - random_state: random seed for reproducibility
    
    Returns:
    - model: trained RandomForestClassifier
    """
    if features is None:
        features = DEFAULT_FEATURES

    X = df[features]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print(f"\n--- Evaluation for {target_column.upper()} ---")
    print("Training samples shape:", X_train.shape)
    print("Test samples shape:", X_test.shape)
    print(classification_report(y_test, y_pred, zero_division=1))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"Test Accuracy for {target_column}: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Training Accuracy for {target_column}: {clf.score(X_train, y_train):.4f}")

    return clf


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def lda_and_rf_classification(df, target_col, n_components=2, n_estimators=100, test_size=0.2, random_state=42):
    """
    Applies LDA for dimensionality reduction and trains a Random Forest classifier on the transformed data.

    Parameters:
    - df: DataFrame with features and labels
    - target_col: Target column name (e.g., 'depression', 'stress', 'anxiety')
    - n_components: Number of LDA components
    - n_estimators: Number of trees in Random Forest
    - test_size: Test split ratio
    - random_state: Seed for reproducibility
    """
    # Drop target columns and metadata to get features
    drop_cols = ['depression', 'anxiety', 'stress', 'Database Collectors', 'File Number user', 'Directory']
    features = df.drop(columns=drop_cols, errors='ignore')
    target = df[target_col]

    # Apply LDA
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_lda = lda.fit_transform(features, target)

    # Add LDA components to DataFrame (optional)
    df['LDA1'] = X_lda[:, 0]
    if n_components > 1:
        df['LDA2'] = X_lda[:, 1]

    # Scatter plot of LDA
    plt.scatter(X_lda[:, 0], X_lda[:, 1] if n_components > 1 else [0]*len(X_lda), c=target, cmap='viridis')
    plt.xlabel('LDA1')
    if n_components > 1:
        plt.ylabel('LDA2')
    plt.title(f'LDA Scatter Plot for {target_col}')
    plt.colorbar(label=target_col)
    plt.show()

    # Classification using Random Forest
    X_train, X_test, y_train, y_test = train_test_split(X_lda, target, test_size=test_size, random_state=random_state)
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    train_pred = clf.predict(X_train)

    print(f"\n--- {target_col.upper()} Classification ---")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Training Accuracy: {accuracy_score(y_train, train_pred):.4f}")

    return clf  # Return model if needed


from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt

def pca_rf_classifier(data, target_col, threshold, n_components=2, n_estimators=100, test_size=0.2, random_state=42):
    """
    Apply PCA and train a Random Forest classifier on a binarized target.

    Parameters:
    - data: DataFrame
    - target_col: Target column name ('depression', 'stress', 'anxiety')
    - threshold: Cut-off value to binarize the target
    - n_components: PCA components
    - n_estimators: Number of trees in RF
    - test_size: Fraction of test data
    - random_state: Reproducibility

    Returns:
    - Trained classifier and accuracy
    """

    # Prepare feature and binary target
    X = data.drop(['Database Collectors', 'File Number user', 'Directory', 'depression', 'anxiety', 'stress'], axis=1)
    X = (X - np.mean(X)) / np.std(X)  # Standardization
    y = np.where(data[target_col] > threshold, 1, 0)

    # Apply PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)

    # Optional: 3D Scatter plot for visual understanding (if depression)
    if target_col == 'depression':
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], data['depression'], c=data['depression'], cmap=plt.cm.jet)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_zlabel('Depression')
        plt.colorbar(scatter)
        plt.title("3D PCA Scatter (Depression vs Components)")
        plt.show()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=test_size, random_state=random_state)

    # Train classifier
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- {target_col.upper()} Classification (Threshold: {threshold}) ---")
    print(f"Test Accuracy: {acc * 100:.2f}%")

    # Percentage breakdown
    pct_pos = (np.sum(y_test) / len(y_test)) * 100
    pct_neg = 100 - pct_pos
    print(f"Positive Class (> {threshold}): {pct_pos:.2f}% | Negative Class: {pct_neg:.2f}%")

    return clf, acc


def _demo_dataframe(n_samples=300, random_state=42):
    """
    Build a small synthetic dataset with the same column names as DEFAULT_FEATURES
    and ordinal targets for depression/anxiety/stress. Helpful for quick sanity checks
    without the raw EMOTHAW data.
    """
    rng = np.random.default_rng(random_state)
    air_time = rng.gamma(shape=2.0, scale=1.5, size=n_samples)
    paper_time = rng.gamma(shape=3.0, scale=1.2, size=n_samples)
    total_time = air_time + paper_time + rng.normal(0.2, 0.05, size=n_samples)
    strokes = rng.poisson(lam=12, size=n_samples) + 1

    base = (
        0.3 * air_time
        - 0.4 * paper_time
        + 0.2 * total_time
        + 0.1 * strokes
        + rng.normal(0, 0.5, size=n_samples)
    )

    def to_levels(values, bins):
        return np.digitize(values, bins)

    df = pd.DataFrame(
        {
            DEFAULT_FEATURES[0]: air_time,
            DEFAULT_FEATURES[1]: paper_time,
            DEFAULT_FEATURES[2]: total_time,
            DEFAULT_FEATURES[3]: strokes,
        }
    )

    df["depression"] = to_levels(base + rng.normal(0, 0.6, size=n_samples), [-1, 0.5, 1.2, 2.0])
    df["anxiety"] = to_levels(base + rng.normal(0, 0.5, size=n_samples), [-0.8, 0.4, 1.0, 1.8])
    df["stress"] = to_levels(base + rng.normal(0, 0.4, size=n_samples), [-0.5, 0.3, 0.9, 1.6])
    return df


def _resolve_feature_columns(df, requested_features):
    """
    Choose which feature columns to use.
    """
    target_cols = {"depression", "anxiety", "stress"}
    metadata_cols = {"Database Collectors", "File Number user", "Directory"}

    if requested_features:
        missing = set(requested_features) - set(df.columns)
        if missing:
            raise ValueError(f"Requested features missing from data: {missing}")
        return requested_features

    if all(col in df.columns for col in DEFAULT_FEATURES):
        return DEFAULT_FEATURES

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    auto = [c for c in numeric_cols if c not in target_cols and c not in metadata_cols]
    if not auto:
        raise ValueError("No numeric feature columns found to train on.")
    return auto


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate emotion classifiers.")
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=Path("features.csv"),
        help="Path to the engineered features CSV.",
    )
    parser.add_argument(
        "--targets",
        nargs="*",
        default=["depression", "anxiety", "stress"],
        help="Targets to train on.",
    )
    parser.add_argument(
        "--features",
        nargs="*",
        default=None,
        help="Explicit feature column names to use (space separated).",
    )
    parser.add_argument("--n-estimators", type=int, default=100, help="Trees for RandomForest.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with a synthetic demo dataset (no external files needed).",
    )
    args = parser.parse_args()

    if args.demo:
        df = _demo_dataframe()
        print("Running with synthetic demo data (no external files).")
    else:
        if not args.features_csv.exists():
            raise FileNotFoundError(
                f"Features file not found at {args.features_csv}. "
                "Run preprocessing to generate it or use --demo."
            )
        df = pd.read_csv(args.features_csv)
        print(f"Loaded features from {args.features_csv} with shape {df.shape}.")

    feature_cols = _resolve_feature_columns(df, args.features)
    print(f"Using feature columns: {feature_cols}")

    for target in args.targets:
        if target not in df.columns:
            print(f"Skipping {target}: column not found.")
            continue
        train_and_evaluate_rf(
            df,
            target_column=target,
            features=feature_cols,
            n_estimators=args.n_estimators,
            test_size=args.test_size,
        )


if __name__ == "__main__":
    main()

