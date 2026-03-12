
import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class PersonalityDataset(Dataset):
    """
    Dataset for Handwriting and Personality Traits.
    Expects a CSV with filename and binary trait columns.
    """
    def __init__(self, img_dir, csv_file, transform=None):
        self.img_dir = img_dir
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        
        # Define explicit Big Five columns for the personality traits
        self.label_cols = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
        # Filter to only existing columns in the CSV
        self.label_cols = [c for c in self.label_cols if c in self.data.columns]
        print(f"Using trait labels: {self.label_cols}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Load Image
        # Check for common extensions if not in filename
        img_name = str(row[0]) # Assuming first col is filename
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("RGB")
        except:
             # Fallback if extension missing
             if not img_name.endswith('.png'):
                 img_path += '.png'
             image = Image.open(img_path).convert("RGB")
             

        if self.transform:
            image = self.transform(image)
            
        # Load Labels
        labels = torch.tensor(row[self.label_cols].values.astype(float), dtype=torch.float32)
        
        return image, labels
