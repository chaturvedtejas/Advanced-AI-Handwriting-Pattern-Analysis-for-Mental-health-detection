import pandas as pd
from agentic_pipeline import AgenticMentalHealthClassifier

# Load dataset
df = pd.read_csv("darwin dataset.csv")

X = df.drop(columns=["ID", "class"])
y = df["class"].map({"H": 0, "P": 1})

agent = AgenticMentalHealthClassifier(feature_k=80)

# Validate
agent.validate_data(df)

# 5-Fold CV
results = agent.cross_validate(X, y)

# Train final models
agent.train_final_models(X, y)

# Test with first sample
sample = X.iloc[[0]]
output = agent.predict_with_routing(sample)

print("\nAgentic Prediction Output:")
print(output)
