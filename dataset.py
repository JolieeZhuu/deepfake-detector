"""
dataset.py - loading and preprocessing the dataset
"""

from torch.utils.data import Dataset, DataLoader, Subset
import os
from torchvision import transforms, datasets
import torch
from collections import Counter
import numpy as np
import random

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)
torch.manual_seed(RNG_SEED)
rng = torch.Generator().manual_seed(RNG_SEED)


do_confirm_analytics = True # toggle false if this is not wanted
serialize_datasets = False # warning, toggling true will take VERY long. writing to disc is no joke lol

# ------------------------------------------------------------------
# Data Preprocessing
# ------------------------------------------------------------------

# Define the train image preprocessing (with random augment to improve model generalization)
train_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225]) # Normalize using standard ImageNet statistics
])

# Define validate/testing dataset image preprocessing (don't random augment)
test_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])


#### THE BELOW IS PREV CODE TO PARTITION TRAIN DIRECTORY DATASET INTO TRAIN + VALIDATION
### CHANGELOG: we no longer partition, we keep the entire train dataset as train.




# # ------------------------------------------------------------------
# # Random partition of train dataset to train & validate (80% / 20% split)
# # ------------------------------------------------------------------
# # btw fake = 0 and real = 1 as per dataset.class_to_idx

# # create the train and validate datasets and apply appropriate transformations
# full_dataset = datasets.ImageFolder("data/rvf10k/train")
# tmp_dataset_1 = datasets.ImageFolder("data/rvf10k/train", transform=train_preprocess)
# tmp_dataset_2 = datasets.ImageFolder("data/rvf10k/train", transform=validate_test_preprocess)

# # set seed for reproducibility
# rng = torch.Generator().manual_seed(RNG_SEED)

# num_imgs = len(full_dataset)

# train_size = int(0.8 * num_imgs)

# # Shuffle the indices of the dataset
# shuffled_indices = torch.randperm(num_imgs, generator=rng).tolist()

# train_indices = shuffled_indices[:train_size] # start, then up to train_size
# validate_indices = shuffled_indices[train_size:] # train_size, then up to end

# # Cut down the two datasets above to partition to train and validate
# train_dataset = Subset(tmp_dataset_1, train_indices)
# validate_dataset = Subset(tmp_dataset_2, validate_indices)



# ------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------
train_dataset = datasets.ImageFolder(
    "data/rvf10k/train", 
    transform=train_preprocess
)
test_dataset = datasets.ImageFolder(
    "data/rvf10k/test",
    transform=test_preprocess
)

# ------------------------------------------------------------------
# Create DataLoaders
# ------------------------------------------------------------------
# decrease batch_size if your computer is a potato
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    generator=rng
)

# validate_loader = DataLoader(
#     validate_dataset,
#     batch_size=32,
#     shuffle=False
# )

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# ------------------------------------------------------------------
# Print/confirm dataset analytics
# ------------------------------------------------------------------

if do_confirm_analytics:
    # print out number of real/fake images in the train/test datasets
    print("Class labels:", train_dataset.class_to_idx)
    print(f"Image Count:\n\t- Train: {len(train_dataset)}\n\t- Test: {len(test_dataset)}")
    # train_labels = [
    #     full_dataset.targets[i]
    #     for i in train_indices
    # ]
    # val_labels = [
    #     full_dataset.targets[i]
    #     for i in validate_indices
    # ]
    # print("Number of real/fake images in train/val:")
    # print("Train:", Counter(train_labels))
    # print("Validation:", Counter(val_labels))

# ------------------------------------------------------------------
# Save datasets to file for Jolie :(
# ------------------------------------------------------------------
def save_dataset(loader, filename):
    # when iter. through the loader, it gives batches of 32 (image, label)
    images_list = []
    labels_list = []

    for images, labels in loader:
        images_list.append(images)
        labels_list.append(labels)

    # concat images_list = [batch1, batch2, batch3, ...] into one big tensor of images = [batch1batch2batch3...]
    images = torch.cat(images_list)
    labels = torch.cat(labels_list)
    # serialize as dict
    torch.save({
        "images": images,
        "labels": labels
    }, filename)

    print(f"Saved {filename}")

# Save all three datasets
if serialize_datasets:
    print("saving....")
    os.makedirs("data/preprocessed", exist_ok=True)
    save_dataset(train_loader, "data/preprocessed/train.pt")
    # save_dataset(validate_loader, "data/preprocessed/validation.pt")
    save_dataset(test_loader, "data/preprocessed/test.pt")
    print("successfully saved. exiting.")