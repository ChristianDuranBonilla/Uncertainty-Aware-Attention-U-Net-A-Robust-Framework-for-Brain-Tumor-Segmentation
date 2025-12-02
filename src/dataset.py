import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import os
import glob

class BrainTumorDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load Image
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load Mask
        mask_path = self.mask_paths[idx]
        mask = cv2.imread(mask_path, 0)
        
        # Apply Augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        else:
            # Fallback resize
            image = cv2.resize(image, (256, 256))
            mask = cv2.resize(mask, (256, 256))
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float() / 255.0

        # Ensure mask is (1, H, W) and normalized
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        
        # Binary mask check
        mask = mask.float() / 255.0 if mask.max() > 1.0 else mask.float()
            
        return image, mask

def get_dataloaders(data_dir, batch_size):
    mask_files = glob.glob(os.path.join(data_dir, '*/*_mask.tif'))
    image_files = [m.replace('_mask', '') for m in mask_files]

    train_x, val_x, train_y, val_y = train_test_split(
        image_files, mask_files, test_size=0.2, random_state=42
    )
    
    # Forces the model to learn shapes, preventing "all-black" collapse
    train_transform = A.Compose([
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
        ToTensorV2()
    ])
    
    train_ds = BrainTumorDataset(train_x, train_y, transform=train_transform)
    val_ds = BrainTumorDataset(val_x, val_y, transform=val_transform)
    
    # num_workers=0 is safer for Windows to avoid process errors
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader