
import torch
import torch.nn as nn
from torchvision import models

class ResNetFeatureExtractor(nn.Module):
    """
    ResNet18 Feature Extractor.
    - Loads pretrained ImageNet weights.
    - Removes the final classification layer (fc).
    - Outputs a 512-dimensional embedding vector.
    """
    def __init__(self, pretrained=True, num_classes=None):
        super(ResNetFeatureExtractor, self).__init__()
        # Load standard ResNet18
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Remove the final Fully Connected layer
        # ResNet18 structure: [conv1, bn1, relu, maxpool, layer1...layer4, avgpool, fc]
        # We keep everything up to avgpool.
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        
        # Add head for classification if num_classes is provided
        self.num_classes = num_classes
        if self.num_classes:
            self.classifier = nn.Linear(512, num_classes)
        
        # Freeze early layers to retain low-level features (edges, textures)
        for param in list(self.features.parameters())[:6]:  
            param.requires_grad = False

    def forward(self, x):
        """
        Input: [Batch, 3, 224, 224]
        Output: [Batch, 512] OR [Batch, num_classes] if classifier exists
        """
        x = self.features(x)
        x = x.view(x.size(0), -1) # Flatten [Batch, 512]
        
        if self.num_classes:
            return self.classifier(x) # Return logits [Batch, num_classes]
            
        return x
