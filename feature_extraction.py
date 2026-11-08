"""
feature_extraction.py - extracting features using ResNet(?), and final processing

Unless you find a different method/easier model, please follow this tutorial:
https://www.youtube.com/watch?v=irAfQGi_zrQ
"""

import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import models

# in case we want to switch between another model of ResNet
backbones = {
    "resnet18": models.resnet18,
    "wide_resnset50": models.wide_resnet50_2,
    "resnext50_32x4d": models.resnext50_32x4d,
    "resnet50": models.resnet50
}

class FeatureExtraction(nn.Module):
    def __init__(self, backbone_name, layer_indices, device):
        super().__init__
        self.backbone = backbones[backbone_name](weights = True)
        # above line of code is equivalent to checking which backbone model you're using, and setting it the class to that model

def feature_extraction():
    """
    Some description!
    
    Args:
        Something!
        
    Returns:
        Something!
    """
    # TODO