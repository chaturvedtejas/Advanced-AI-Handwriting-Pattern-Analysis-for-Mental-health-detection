
import os
import sys

# Ensure src is in path
sys.path.append(os.path.abspath("src"))

from inference_engine import InferenceEngine

def verify_inference():
    print(">>> Initializing Inference Engine...")
    engine = InferenceEngine()
    
    # 1. Take two different images
    img_dir = "dataset/handwriting/train_v2/train"
    img1 = os.path.join(img_dir, "TRAIN_00001.jpg")
    img2 = os.path.join(img_dir, "TRAIN_00002.jpg")
    
    # 2. Run inference
    # Using a dummy DASS score of 50
    results1 = engine.predict(img1, dass_total_score=50)
    results2 = engine.predict(img2, dass_total_score=50)
    
    print("\n--- TEST: Image 1 (TRAIN_00001) ---")
    print(f"Personality Risk: {results1['personality_risk']:.4f}")
    print("Traits:", {k: f"{v:.4f}" for k, v in results1['traits'].items()})
    
    print("\n--- TEST: Image 2 (TRAIN_00002) ---")
    print(f"Personality Risk: {results2['personality_risk']:.4f}")
    print("Traits:", {k: f"{v:.4f}" for k, v in results2['traits'].items()})
    
    # Check if identical (very unlikely with real weights)
    if results1['personality_risk'] == results2['personality_risk']:
        print("\n[WARNING] Results are IDENTICAL! Check if model is stuck or weights are random.")
    else:
        print("\n[SUCCESS] Results differ between samples. Personality model is reacting to image features.")

if __name__ == "__main__":
    verify_inference()
