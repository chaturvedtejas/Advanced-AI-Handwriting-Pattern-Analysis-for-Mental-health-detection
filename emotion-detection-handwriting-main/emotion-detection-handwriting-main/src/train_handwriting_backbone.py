
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from torchvision import models, transforms
from tqdm import tqdm
import numpy as np

# Standard Transforms
def get_backbone_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class HandwritingNamesDataset(Dataset):
    def __init__(self, img_dir, csv_file, name_to_idx, transform=None):
        self.img_dir = img_dir
        self.data = pd.read_csv(csv_file)
        # Filter out rows with missing filenames or identities
        self.data = self.data.dropna(subset=['FILENAME', 'IDENTITY'])
        self.name_to_idx = name_to_idx
        self.transform = transform

    def __len__(self):
        # Limiting samples for faster CPU training in current environment
        return min(len(self.data), 2000)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_name = row['FILENAME']
        name = str(row['IDENTITY']).upper()
        
        img_path = os.path.join(self.img_dir, img_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            # Skip missing images by returning a zero tensor (simple fallback)
            return torch.zeros(3, 224, 224), 0

        if self.transform:
            image = self.transform(image)
            
        label = self.name_to_idx.get(name, 0)
        return image, label

def train_backbone(img_dir, train_csv, val_csv, epochs=5, batch_size=64, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Pretraining Backbone on {device}")

    # 1. Prepare Label Mapping
    train_df = pd.read_csv(train_csv).dropna(subset=['IDENTITY'])
    unique_names = train_df['IDENTITY'].astype(str).str.upper().unique()
    name_to_idx = {name: i for i, name in enumerate(unique_names)}
    num_classes = len(unique_names)
    print(f"Total Unique Names (Classes): {num_classes}")

    # 2. Dataloaders
    transform = get_backbone_transforms()
    train_ds = HandwritingNamesDataset(img_dir, train_csv, name_to_idx, transform=transform)
    val_ds = HandwritingNamesDataset(img_dir, val_csv, name_to_idx, transform=transform)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # 3. Model
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, num_classes)
    model.to(device)

    # 4. Optimizer & Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 5. Training Loop
    os.makedirs("models/checkpoints", exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Pretrain]")
        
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
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        print(f"Epoch {epoch+1}: Loss: {running_loss/len(train_loader):.4f} | Val Accuracy: {acc:.2f}%")

    # 6. Save Backbone Only
    # Extract backbone (all layers except the final fc layer)
    backbone_state = {k: v for k, v in model.state_dict().items() if not k.startswith('fc.')}
    torch.save(backbone_state, "models/checkpoints/resnet_handwriting_backbone.pth")
    print(">>> Handwriting Backbone Saved to models/checkpoints/resnet_handwriting_backbone.pth")

if __name__ == "__main__":
    img_dir = "dataset/handwriting/train_v2/train"
    train_csv = "dataset/handwriting/written_name_train_v2.csv"
    val_csv = "dataset/handwriting/written_name_validation_v2.csv"
    
    if os.path.exists(img_dir) and os.path.exists(train_csv):
        train_backbone(img_dir, train_csv, val_csv)
    else:
        print("Error: Name dataset paths not found.")
