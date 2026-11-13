"""
feature_extraction.py - extracting features using ResNet-18, and final processing

Followed this tutorial (I linked the GitHub repo as well):
https://www.youtube.com/watch?v=irAfQGi_zrQ
https://github.com/DeepKnowledge1/ml/blob/main/Supervised_Learning/CNN/feature_extraction.py/feature_extraction_using_resnet18.ipynb

PLEASE DON'T RUN THIS, ACCESS THE FEATURES IN THE data/features.npz FILE. THANKS!!!
"""

import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import transforms
from torchvision import models
from PIL import Image
import os
import numpy as np # we'll be dealing with everything in np

# in case we want to switch between another model of ResNet
backbones = {
    "resnet18": models.resnet18,
    "wide_resnset50": models.wide_resnet50_2,
    "resnext50_32x4d": models.resnext50_32x4d,
    "resnet50": models.resnet50
}

def concatenate_layers(layers):
    """
    Combines the 4 layers generated from the ResNet-18 model into one Tensor with stacks combined

    Args:
        layers (Tensor): stack x grid (mxm), with each data point acting as a "feature". For instance,
        layer 1 is 64x(56x56), meaning it has 64 "filters" each with a 56x56 grid of data points, most
        likely collecting squares within the image (i.e. referred to as "kernels")

    Returns:
        embeddings (Tensor): a Tensor with stacks combined, but can still with indexed
    """
    size = layers[0].shape[-2:]
    resized_layers = [F.interpolate(layer, size=size, mode="nearest") if layer.shape[-2:] != size else layer for layer in layers]
    return torch.cat(resized_layers, dim=1)
    
class FeatureExtraction(nn.Module):
    def __init__(self, backbone_name, layer_indices, device):
        super().__init__()
        self.backbone = backbones[backbone_name](weights = True)
        # above line of code is equivalent to checking which backbone model you're using, and setting it the class to that model
        self.device = device
        self.layer_indices = layer_indices
    
    def forward(self, batch, layer_hook=None):
        with torch.no_grad(): # since we aren't training, only extracting
            batch = self.backbone.conv1(batch)
            batch = self.backbone.bn1(batch)
            batch = self.backbone.relu(batch)
            batch = self.backbone.maxpool(batch)
            
            layer1 = self.backbone.layer1(batch)
            layer2 = self.backbone.layer2(layer1)
            layer3 = self.backbone.layer3(layer2)
            layer4 = self.backbone.layer4(layer3)
            layers = [layer1,layer2,layer3,layer4]
            
            if self.layer_indices is not None:
                layers = [layers[i] for i in self.layer_indices] # will add any additional layers from what we created
            if layer_hook:
                layers = [layer_hook(layer) for layer in layers]
            embeddings = concatenate_layers(layers) # merges all layers together
            
            # pretty important thing to do; since 1 layer assumed, simply apply GAP like so
            gap = nn.AdaptiveAvgPool2d((1,1)) # average all 56x56 (assume one layer)
            embeddings = gap(embeddings)
            
            return embeddings, layers

def feature_extract(directory, type):
    """
    Iterates through all files from specified directory (assumed to be images), and apply feature extraction functions
    defined above to return a mx64 numpy array

    Args:
        directory (string): the directory where image files belong

    Returns:
        features (np array): a mx64 numpy array filled with features for each image (~3500 per folder)
    """
    features = np.array([]) # every row is an image, every column is a feature
    files = [file for file in os.scandir(directory) if file.is_file]
    print(len(files))
    for i, file in enumerate(files, start=1):
        # if i>=10: break
        img = Image.open(file.path).convert("RGB")
        batch = transform(img).unsqueeze(0).to(device) # type: ignore
        embeddings, layers = extractor(batch)
        image_features = np.reshape(embeddings.numpy(), (1, 64))
        if features.size == 0:
            features = image_features
        else:
            features = np.vstack([features, image_features])
        print("iteration: ", i) # debugging purposes
        print(features.shape)
    labels = np.array([[type] * features.shape[0]]).reshape((features.shape[0], 1))
    features = np.hstack((features, labels))
    print(features)
    print("features: ", features.shape)
    return features

if __name__ == "__main__":
    # intialize our model, and device specs
    device = torch.device("cpu") # assuming nobody has cuda, it doesn't really matter
    extractor = FeatureExtraction(
        backbone_name="resnet18",
        # layer_indices=[0,1,2,3],
        layer_indices=[0], # for now only extract first layer of features, 64x56x56
        device=device
    )

    # will need to call the preprocessing - Aaron's part, I will replace this code
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # # testing with 1 image:
    # img = Image.open("data/rvf10k/train/fake/0AS16QER71.jpg").convert("RGB")
    # batch = transform(img).unsqueeze(0).to(device)
    # embeddings, layers = extractor(batch)
    # print("embeddings: ",  embeddings.shape)
    # print(embeddings)
    # print(np.reshape(embeddings.numpy(), (1, 64)))
    
    # # channels are features in a sense, stacked on top of one another, each 
    # that means ~ 3 million features per image=data point...there has to be a better way
    # print("layer 1: ", layers[0].shape) # expected is 64 channels, each 56x56 grid
    # print("layer 2: ", layers[1].shape) # expected is 128 channels, 28x28 grid
    # print("layer 3: ", layers[2].shape) # expected is 256 channels, 14x14 grid
    # print("layer 4: ", layers[3].shape) # expected is 512 channels, 7x7 grid
    
    # testing with all fake images from training dataset:
    train_fake_feats = feature_extract('data/rvf10k/train/fake', 'fake')
    train_real_feats = feature_extract('data/rvf10k/train/real', 'real')
    test_fake_feats = feature_extract('data/rvf10k/valid/fake', 'fake')
    test_real_feats = feature_extract('data/rvf10k/valid/real', 'real')
    
    # merge train and testing sets
    training_set = np.vstack((train_fake_feats, train_real_feats))
    testing_set = np.vstack((test_fake_feats, test_real_feats))
        
    np.savez('data/features.npz', training=training_set, testing=testing_set)
    
    # read documentation on how to load; example below
    load_feats = np.load('data/features.npz') # this gives ["training", "testing"]
    training_set = load_feats["training"]
    print(training_set)
    print(training_set.shape)
    print(training_set.shape[0])