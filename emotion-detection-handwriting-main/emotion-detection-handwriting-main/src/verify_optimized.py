
import torch
import numpy as np
import pandas as pd
import os
import sys
import json
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, accuracy_score, hamming_loss

# Add src to path
sys.path.append(os.path.abspath("src"))

from personality_dataset import PersonalityDataset
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import get_transforms

def verify():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Verified Evaluation on {device}...")

    img_dir = r"dataset\handwriting\train_v2\train"
    csv_file = r"dataset\handwriting_personality_mapped.csv"
    checkpoint_path = r"models\checkpoints\personality_resnet18_optimized.pth"
    thresh_path = r"models\checkpoints\personality_thresholds.json"

    if not os.path.exists(checkpoint_path) or not os.path.exists(thresh_path):
        print("Required files not found.")
        return

    with open(thresh_path, "r") as f:
        thresholds = json.load(f)

    transform = get_transforms(is_training=False)
    dataset = PersonalityDataset(img_dir, csv_file, transform=transform)
    _, val_dataset = random_split(dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))], 
                                 generator=torch.Generator().manual_seed(42)) # Seed for consistency
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    num_classes = len(dataset.label_cols)
    model = ResNetFeatureExtractor(pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            all_probs.append(torch.sigmoid(outputs).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_labels = (np.vstack(all_labels) > 0.5).astype(int)

    # Apply thresholds
    all_preds = np.zeros_like(all_probs)
    for i, trait in enumerate(dataset.label_cols):
        all_preds[:, i] = (all_probs[:, i] > thresholds[trait]).astype(int)

    # Metrics
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    per_trait_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
    h_acc = 1.0 - hamming_loss(all_labels, all_preds)

    print("\n" + "="*40)
    print("      OPTIMIZED MODEL REPORT")
    print("="*40)
    print(f"Hamming Accuracy: {h_acc*100:.2f}%")
    print(f"Macro F1 Score:   {macro_f1:.4f}")
    print(f"Micro F1 Score:   {micro_f1:.4f}")
    print("-" * 40)
    print(f"{'Trait':<20} | {'Thresh':<8} | {'F1':<8}")
    print("-" * 40)
    for i, trait in enumerate(dataset.label_cols):
        print(f"{trait:<20} | {thresholds[trait]:<8.2f} | {per_trait_f1[i]:.4f}")
    print("="*40)

if __name__ == "__main__":
    verify()
