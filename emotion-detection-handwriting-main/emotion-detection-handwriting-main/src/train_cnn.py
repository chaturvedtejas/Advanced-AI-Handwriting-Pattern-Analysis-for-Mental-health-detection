
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import HandwritingDataset, get_transforms
import numpy as np
import os
import argparse

def train_feature_extractor(data_dir, batch_size=32, num_workers=0):
    """
    Computes the Global Centroid and Max Distance for inference normalization.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Dataset & Loader
    transform = get_transforms(is_training=False) # No aug for centroid calc
    dataset = HandwritingDataset(root_dir=data_dir, transform=transform)
    
    if len(dataset) == 0:
        print(f"Error: No images found in {data_dir}")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # 2. Model
    model = ResNetFeatureExtractor(pretrained=True).to(device)
    model.eval()

    # 3. Extract Embeddings
    all_embeddings = []
    print("Extracting features from training set...")
    
    with torch.no_grad():
        for images, _ in dataloader:
            images = images.to(device)
            embeddings = model(images)
            all_embeddings.append(embeddings.cpu())

    # Stack: [N, 512]
    all_embeddings = torch.cat(all_embeddings, dim=0)
    print(f"Extracted embeddings shape: {all_embeddings.shape}")

    # 4. Compute Centroid
    centroid = torch.mean(all_embeddings, dim=0) # [512]
    print("Computed Global Centroid.")

    # 5. Compute Distances (Cosine)
    # Cosine Distance = 1 - Cosine Similarity
    distances = []
    for emb in all_embeddings:
        sim = F.cosine_similarity(emb.unsqueeze(0), centroid.unsqueeze(0))
        dist = 1.0 - sim.item()
        distances.append(dist)

    max_distance = max(distances)
    print(f"Max Cosine Distance Observed: {max_distance:.4f}")

    # 6. Save Artifacts
    os.makedirs("models/checkpoints", exist_ok=True)
    
    np.save("models/checkpoints/centroid.npy", centroid.numpy())
    np.save("models/checkpoints/max_distance.npy", np.array([max_distance]))
    torch.save(model.state_dict(), "models/checkpoints/resnet18_feature_extractor.pth")
    
    print("Training Complete. Artifacts saved to models/checkpoints/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw_images", help="Path to training images")
    args = parser.parse_args()
    
    train_feature_extractor(args.data_dir)
