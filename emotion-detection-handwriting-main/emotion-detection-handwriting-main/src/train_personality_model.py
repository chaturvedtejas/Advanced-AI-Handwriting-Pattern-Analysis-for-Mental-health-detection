
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from personality_dataset import PersonalityDataset
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import get_transforms
import os
import argparse
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

def train_personality_model(img_dir, csv_file, backbone_path=None, epochs=15, batch_size=16, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning Personality Model on device: {device}")

    # 1. Dataset
    transform = get_transforms(is_training=True)
    dataset = PersonalityDataset(img_dir, csv_file, transform=transform)
    num_traits = len(dataset.label_cols)
    print(f"Fine-tuning for {num_traits} traits: {dataset.label_cols}")
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 2. Model with Backbone Loading
    # We initialize the model with the classification head
    model = ResNetFeatureExtractor(pretrained=True, num_classes=num_traits)
    
    if backbone_path and os.path.exists(backbone_path):
        print(f"Loading Handwriting Backbone Weights from {backbone_path}...")
        # Load weights into the backbone part of our extractor
        # ResNetFeatureExtractor.features is the Sequential backbone
        backbone_state = torch.load(backbone_path, map_location=device)
        
        # Mapping resnet keys to our features prefix if necessary, but here we just use the backbone directly
        # If the backbone_path was saved as a dict of resnet layers, we need strict=False
        model.load_state_dict(backbone_state, strict=False)
    else:
        print("Warning: No backbone path found. Using ImageNet weights only.")

    # 3. Freeze Early Blocks (Phase 2 Strategy: Freeze first 3 blocks)
    # ResNet18 structure in features sequential:
    # 0: conv1, 1: bn1, 2: relu, 3: maxpool, 4: layer1, 5: layer2, 6: layer3, 7: layer4
    # Freezing first 3 layers (0,1,2,3) + layer1(4) + layer2(5)
    for i, child in enumerate(model.features.children()):
        if i <= 5: # Freeze up to layer2
            for param in child.parameters():
                param.requires_grad = False
    
    model.to(device)

    # 4. Optimization
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_macro_f1 = 0.0
    os.makedirs("models/checkpoints", exist_ok=True)

    # 5. Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Fine-tune]")
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        # Validation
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

        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        # Metrics (Binarize for F1 calculation)
        all_preds_bin = (all_preds > 0.5).astype(int)
        all_labels_bin = (all_labels > 0.5).astype(int)
        
        f1_per_trait = f1_score(all_labels_bin, all_preds_bin, average=None, zero_division=0)
        macro_f1 = np.mean(f1_per_trait)
        
        print(f"Epoch {epoch+1}: Loss: {running_loss/len(train_loader):.4f} | Macro F1: {macro_f1:.4f}")
        for i, trait in enumerate(dataset.label_cols):
             print(f"  - {trait}: {f1_per_trait[i]:.4f}")

        # Save Best
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), "models/checkpoints/personality_resnet18_finetuned.pth")
            print(">>> Best Fine-tuned Model Saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", type=str, default="handwriting/images", help="Folder of images")
    parser.add_argument("--csv", type=str, default="handwriting/labels.csv", help="CSV with traits")
    parser.add_argument("--backbone", type=str, default="models/checkpoints/resnet_handwriting_backbone.pth", help="Backbone .pth")
    args = parser.parse_args()
    
    train_personality_model(args.img_dir, args.csv, args.backbone)
