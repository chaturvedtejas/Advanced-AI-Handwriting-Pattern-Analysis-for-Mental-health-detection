
import torch
import numpy as np
import pandas as pd
import os
import sys
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, accuracy_score, hamming_loss

# Add src to path
sys.path.append(os.path.abspath("src"))

from personality_dataset import PersonalityDataset
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import get_transforms

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating Personality Model on {device}...")

    img_dir = r"dataset\handwriting\train_v2\train"
    csv_file = r"dataset\handwriting_personality_mapped.csv"
    checkpoint_path = r"models\checkpoints\personality_resnet18_finetuned.pth"

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    # Load Dataset
    transform = get_transforms(is_training=False)
    dataset = PersonalityDataset(img_dir, csv_file, transform=transform)
    _, val_dataset = random_split(dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))])
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # Load Model
    num_classes = len(dataset.label_cols)
    model = ResNetFeatureExtractor(pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.sigmoid(outputs) > 0.5
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.vstack(all_preds).astype(int)
    all_labels = (np.vstack(all_labels) > 0.5).astype(int)

    # Calculate Metrics
    # 1. Exact Match Ratio (Subset Accuracy)
    exact_match = accuracy_score(all_labels, all_preds)
    
    # 2. Hamming Score (Label-based Accuracy)
    # Hamming Score = 1 - Hamming Loss
    h_loss = hamming_loss(all_labels, all_preds)
    hamming_accuracy = 1.0 - h_loss

    # 3. F1 Scores
    f1_per_trait = f1_score(all_labels, all_preds, average=None, zero_division=0)
    macro_f1 = np.mean(f1_per_trait)

    # 4. Support Counts
    label_counts = np.sum(all_labels, axis=0)
    pred_counts = np.sum(all_preds, axis=0)

    print("\n" + "="*40)
    print("      PERSONALITY MODEL PERFORMANCE")
    print("="*40)
    print(f"Total Test Samples: {len(all_labels)}")
    print(f"Exact Match Ratio (Accuracy): {exact_match*100:.2f}%")
    print(f"Hamming Accuracy (Per-Label): {hamming_accuracy*100:.2f}%")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print("-" * 40)
    print(f"{'Trait':<20} | {'F1':<7} | {'GT Count':<8} | {'Pred Count':<10}")
    print("-" * 40)
    for i, trait in enumerate(dataset.label_cols):
        print(f"{trait:<20} | {f1_per_trait[i]:.4f}  | {int(label_counts[i]):<8} | {int(pred_counts[i]):<10}")
    print("="*40)

if __name__ == "__main__":
    evaluate()
