
import torch
import torch.nn.functional as F
import numpy as np
import os
import json
from PIL import Image
from cnn_resnet import ResNetFeatureExtractor
from dataset_loader import get_transforms

class InferenceEngine:
    """
    Handles Personality Trait Prediction and Risk Fusion using Fine-tuned ResNet18.
    """
    def __init__(self, checkpoint_dir="models/checkpoints", trait_list=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = checkpoint_dir
        
        # Traits to predict (Match with Personality Dataset)
        self.trait_list = trait_list if trait_list else [
            "Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"
        ]
        self.num_classes = len(self.trait_list)
        
        self.model = None
        self.thresholds = None
        self._load_model()
        self._load_thresholds()

    def _load_model(self):
        try:
            # Initialize ResNet with Classification Head
            self.model = ResNetFeatureExtractor(pretrained=False, num_classes=self.num_classes)
            
            # Load the Optimized Fine-tuned Model
            model_path = os.path.join(self.checkpoint_dir, "personality_resnet18_optimized.pth")
            
            # Fallback to previous model if finetuned not found
            if not os.path.exists(model_path):
                model_path = os.path.join(self.checkpoint_dir, "personality_resnet18.pth")

            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"Loaded Personality Model from {model_path}")
            else:
                print(f"Warning: Model not found at {model_path}. Using random weights.")
            
            self.model.to(self.device).eval()

        except Exception as e:
            print(f"Initialization Error: {e}")

    def _load_thresholds(self):
        try:
            thresh_path = os.path.join(self.checkpoint_dir, "personality_thresholds.json")
            if os.path.exists(thresh_path):
                with open(thresh_path, "r") as f:
                    self.thresholds = json.load(f)
                print(f"Loaded Optimal Thresholds from {thresh_path}")
        except Exception as e:
            print(f"Threshold Loading Error: {e}")

    def predict(self, image_path, dass_total_score):
        """
        Predicts personality traits and computes integrated fusion risk.
        """
        # 1. Preprocess
        transform = get_transforms(is_training=False)
        try:
            image = Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(self.device)
        except Exception as e:
            return {"error": f"Image load failed: {e}"}

        # 2. Inference (Logits -> Sigmoid)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
        trait_probs = {trait: float(prob) for trait, prob in zip(self.trait_list, probs)}
        
        # 3. Personality Risk Formula
        # Risk = 0.4*Neuroticism + 0.2*(1-C) + 0.2*(1-E) + 0.2*(1-A)
        n = trait_probs.get("Neuroticism", 0.5)
        c = trait_probs.get("Conscientiousness", 0.5)
        e = trait_probs.get("Extraversion", 0.5)
        a = trait_probs.get("Agreeableness", 0.5)
        
        personality_risk = (0.4 * n) + (0.2 * (1 - c)) + (0.2 * (1 - e)) + (0.2 * (1 - a))
        personality_risk = min(max(personality_risk, 0.0), 1.0)

        # 4. Derive Depression, Anxiety, Stress from Personality Traits
        o = trait_probs.get("Openness", 0.5)
        
        depression_score = (0.4 * n) + (0.2 * (1 - e)) + (0.2 * (1 - c)) + (0.2 * (1 - a))
        anxiety_score = (0.5 * n) + (0.3 * (1 - c)) + (0.2 * (1 - e))
        stress_score = (0.4 * n) + (0.3 * (1 - c)) + (0.2 * (1 - a)) + (0.1 * (1 - o))
        
        # Normalize to 0-1
        depression_score = min(max(depression_score, 0.0), 1.0)
        anxiety_score = min(max(anxiety_score, 0.0), 1.0)
        stress_score = min(max(stress_score, 0.0), 1.0)

        # 5. Clinical Risk (DASS-21)
        dass_risk = min(max(dass_total_score / 126.0, 0.0), 1.0)

        # 6. Fusion Report
        final_risk = (0.6 * dass_risk) + (0.4 * personality_risk)

        return {
            "traits": trait_probs,
            "depression": float(depression_score),
            "anxiety": float(anxiety_score),
            "stress": float(stress_score),
            "personality_risk": float(personality_risk),
            "dass_risk": float(dass_risk),
            "final_risk": float(final_risk)
        }
