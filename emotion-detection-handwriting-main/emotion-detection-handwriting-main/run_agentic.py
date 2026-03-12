
import os
import sys
import pandas as pd
from agentic_pipeline import EmotionResearchAgent
from sklearn.model_selection import train_test_split

def main():
    print("""
    =======================================================
       RESEARCH-GRADE AGENTIC AI PIPELINE v2.0
    =======================================================
    This module performs multi-model comparison, 
    5-fold Stratified CV, feature visualization,
    and implements Agentic Routing logic.
    =======================================================
    """)

    # 1. Initialize Research Agent
    # Path is 'dataset/darwin dataset.csv' as confirmed previously
    agent = EmotionResearchAgent(dataset_path="dataset/darwin dataset.csv", output_dir="research_outputs")

    # 2. Load and Preprocess Data
    try:
        X, y = agent.load_and_preprocess()
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load data: {e}")
        sys.exit(1)

    # 3. Run Multi-Model Comparison (Cross-Validation)
    # This evaluates RF, XGBoost, SVC, and Logistic Regression
    cv_results = agent.run_cv_comparison(X, y)

    # 4. Train Final Models & Generate Visualizations
    # We'll split once for the final "holdout" evaluation and visualization
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    agent.train_and_visualize(X_train, X_test, y_train, y_test)

    # 5. Demonstrate Agentic Routing Logic
    # We'll take a sample and run it through the agentic routing logic
    agent.log("\n" + "="*40)
    agent.log("DEMONSTRATING AGENTIC ROUTING")
    agent.log("="*40)
    
    # Grab a sample from the test set
    sample_data = X_test.iloc[0].to_dict()
    true_label_idx = y_test.iloc[0]
    true_label = agent.label_encoder.inverse_transform([true_label_idx])[0]
    
    agent.log(f"Input Sample (True Class: {true_label})")
    
    # Run agentic prediction (includes routing if confidence is low)
    pred_label, confidence, reasoning = agent.agentic_predict(sample_data)
    
    agent.log(f"\nFinal Agent Decision: {pred_label}")
    agent.log(f"Final Agent Confidence: {confidence:.4f}")
    agent.log(f"Processing Logic: {reasoning}")
    
    if pred_label == true_label:
        agent.log("-> Result: SUCCESS [OK]")
    else:
        agent.log("-> Result: MISMATCH [X]")

    print("\n" + "="*55)
    print(f" Research Finished. Results logged: {agent.results_log}")
    print(f" Visualizations saved in: {agent.output_dir}/")
    print("="*55)

if __name__ == "__main__":
    main()
