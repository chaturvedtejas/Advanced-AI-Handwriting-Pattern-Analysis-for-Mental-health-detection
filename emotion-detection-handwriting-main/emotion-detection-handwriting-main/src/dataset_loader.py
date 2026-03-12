
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class HandwritingDataset(Dataset):
    """
    Custom Dataset for loading handwriting images from a folder.
    Supports both training (folder iteration) and inference (single file).
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, img_name
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, 224, 224), "error"

def get_transforms(is_training=False):
    """
    Returns standard ImageNet normalization and resizing transforms.
    """
    # ImageNet stats
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if is_training:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(10),  # Slight augmentation regarding handwriting slant
            transforms.RandomHorizontalFlip(), # New requested augmentation
            transforms.ColorJitter(brightness=0.2, contrast=0.2), # New requested augmentation
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
