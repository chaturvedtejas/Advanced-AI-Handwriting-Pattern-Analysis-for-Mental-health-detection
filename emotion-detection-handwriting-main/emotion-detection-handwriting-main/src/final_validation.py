
import torch
import numpy as np
import pandas as pd
import os
import sys
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, confusion_matrix, classification_report
from PIL import Image

# Add src and root to path
sys.path.append(os.path.abspath("src"))
sys.path.append(os.path.abspath("."))

from personality_dataset import PersonalityDataset
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import get_transforms
from inference_engine import InferenceEngine
from dass21_module import DASS21Survey

def run_tests():
    report_data = {
        "functional": "FAIL",
        "performance": {},
        "accuracy": {},
        "bias": [],
        "edge_cases": []
    }

    print("\n--- 1. FUNCTIONAL TESTING ---")
    try:
        engine = InferenceEngine(checkpoint_dir="models/checkpoints")
        survey = DASS21Survey()
        
        test_responses = [1] * 21
        scores = survey.calculate_scores(test_responses)
        d, a, s = scores['depression']['score'], scores['anxiety']['score'], scores['stress']['score']
        
        img_path = r"dataset\handwriting\train_v2\train\TRAIN_00001.jpg"
        if os.path.exists(img_path):
            res = engine.predict(img_path, d + a + s)
            calc_fusion = 0.6 * res['dass_risk'] + 0.4 * res['personality_risk']
            if abs(calc_fusion - res['final_risk']) < 1e-5:
                report_data["functional"] = "PASS"
                print("Functional: PASS")
    except Exception as e:
        print(f"Functional Fail: {e}")

    print("\n--- 2. PERFORMANCE TESTING ---")
    try:
        img_dir = r"dataset\handwriting\train_v2\train"
        samples = [f for f in os.listdir(img_dir) if f.endswith('.jpg')][:20]
        latencies = []
        for s_name in samples:
            path = os.path.join(img_dir, s_name)
            start = time.time()
            _ = engine.predict(path, 21)
            latencies.append((time.time() - start) * 1000)
        
        report_data["performance"]["avg"] = np.mean(latencies)
        report_data["performance"]["max"] = np.max(latencies)
        report_data["performance"]["min"] = np.min(latencies)
        
        sizes = [(os.path.getsize(os.path.join(img_dir, f)), f) for f in samples]
        sizes.sort()
        s_path, l_path = os.path.join(img_dir, sizes[0][1]), os.path.join(img_dir, sizes[-1][1])
        
        t1 = time.time(); engine.predict(s_path, 10); d1 = time.time() - t1
        t2 = time.time(); engine.predict(l_path, 10); d2 = time.time() - t2
        report_data["performance"]["small_latency"] = d1 * 1000
        report_data["performance"]["large_latency"] = d2 * 1000
    except Exception as e:
        print(f"Performance Fail: {e}")

    print("\n--- 3. ACCURACY TESTING ---")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = r"models\checkpoints\personality_resnet18_optimized.pth"
        thresh_path = r"models\checkpoints\personality_thresholds.json"
        csv_file = r"dataset\handwriting_personality_mapped.csv"

        with open(thresh_path, "r") as f:
            thresholds = json.load(f)

        transform = get_transforms(is_training=False)
        dataset = PersonalityDataset(img_dir, csv_file, transform=transform)
        _, val_dataset = random_split(dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))], generator=torch.Generator().manual_seed(42))
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        model = ResNetFeatureExtractor(pretrained=False, num_classes=len(dataset.label_cols))
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.to(device).eval()

        probs, labels = [], []
        with torch.no_grad():
            for imgs, labs in val_loader:
                outputs = model(imgs.to(device))
                probs.append(torch.sigmoid(outputs).cpu().numpy())
                labels.append(labs.numpy())
        
        probs = np.vstack(probs); labels = (np.vstack(labels) > 0.5).astype(int)
        preds = np.zeros_like(probs)
        for i, trait in enumerate(dataset.label_cols):
            preds[:, i] = (probs[:, i] > thresholds[trait]).astype(int)

        report_data["accuracy"]["hamming"] = (1.0 - hamming_loss(labels, preds)) * 100
        report_data["accuracy"]["macro_f1"] = f1_score(labels, preds, average='macro', zero_division=0)
        report_data["accuracy"]["report"] = classification_report(labels, preds, target_names=dataset.label_cols, zero_division=0)
        
        os.makedirs("reports/confusion_matrices", exist_ok=True)
        for i, trait in enumerate(dataset.label_cols):
            cm = confusion_matrix(labels[:, i], preds[:, i])
            plt.figure(figsize=(5,4)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.savefig(f"reports/confusion_matrices/cm_{trait.lower()}.png"); plt.close()
    except Exception as e:
        print(f"Accuracy Fail: {e}")

    print("\n--- 4. BIAS TESTING ---")
    try:
        scenarios = {"Neutral": 0, "High Anxiety": 45, "Extreme Stress": 60}
        for name, val in scenarios.items():
            r = engine.predict(img_path, val)
            report_data["bias"].append(f"{name}: {r['final_risk']:.1%}")
    except Exception as e:
        print(f"Bias Fail: {e}")

    print("\n--- 5. EDGE CASE TESTING ---")
    res = engine.predict("non_existent.jpg", 0)
    report_data["edge_cases"].append(f"Invalid Path: {'PASS' if 'error' in res else 'FAIL'}")

    # Write Final Report
    with open("reports/system_test_report.md", "w") as f:
        f.write("# System Test Report: Emotional Profiling AI\n\n")
        f.write(f"## 1. Functional Status: **{report_data['functional']}**\n\n")
        
        f.write("## 2. Performance Metrics\n")
        f.write(f"- Avg Latency: {report_data['performance'].get('avg', 0):.2f}ms\n")
        f.write(f"- Max Latency: {report_data['performance'].get('max', 0):.2f}ms\n")
        f.write(f"- Small Image Latency: {report_data['performance'].get('small_latency', 0):.2f}ms\n")
        f.write(f"- Large Image Latency: {report_data['performance'].get('large_latency', 0):.2f}ms\n\n")
        
        f.write("## 3. Accuracy Metrics\n")
        f.write(f"- Hamming Accuracy: **{report_data['accuracy'].get('hamming', 0):.2f}%**\n")
        f.write(f"- Macro F1 Score: **{report_data['accuracy'].get('macro_f1', 0):.4f}**\n\n")
        f.write("### Classification Report\n")
        f.write("```\n" + report_data["accuracy"].get("report", "") + "\n```\n\n")
        
        f.write("## 4. Bias Stability Observation\n")
        for b in report_data["bias"]:
            f.write(f"- {b}\n")
        f.write("\n")
        
        f.write("## 5. Edge Case Handling\n")
        for ec in report_data["edge_cases"]:
            f.write(f"- {ec}\n")

    print("\nReport generated: reports/system_test_report.md")

if __name__ == "__main__":
    run_tests()
