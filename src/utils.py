import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2

def calculate_metrics(pred, target, threshold=0.5):
    """ Calculates Dice, IoU, Precision, and Recall. """
    pred = (pred > threshold).float()
    target = target.float()
    smooth = 1e-5
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    total = pred.sum() + target.sum()
    union = total - intersection
    dice = (2. * intersection + smooth) / (total + smooth)
    iou = (intersection + smooth) / (union + smooth)
    precision = (intersection + smooth) / (pred.sum() + smooth)
    recall = (intersection + smooth) / (target.sum() + smooth)
    return dice.item(), iou.item(), precision.item(), recall.item()

def save_metrics(history, path):
    with open(path, 'w') as f:
        json.dump(history, f, indent=4)

def predict_with_uncertainty(model, image, n_augmentations=8):
    """
    Performs Test-Time Augmentation (TTA) for inference.
    Returns: Mean Prediction (Mask) and Variance (Uncertainty).
    """
    model.eval()
    predictions = []
    
    with torch.no_grad():
        # 1. Standard
        pred = model(image).sigmoid() # Ensure 0-1 range
        predictions.append(pred.cpu().numpy()[0, 0])
        
        # 2. Flip H
        img_h = torch.flip(image, [3])
        pred_h = torch.flip(model(img_h).sigmoid(), [3])
        predictions.append(pred_h.cpu().numpy()[0, 0])

        # 3. Flip V
        img_v = torch.flip(image, [2])
        pred_v = torch.flip(model(img_v).sigmoid(), [2])
        predictions.append(pred_v.cpu().numpy()[0, 0])
    
    predictions = np.array(predictions)
    mean_pred = np.mean(predictions, axis=0)
    uncertainty = np.var(predictions, axis=0)
    
    return mean_pred, uncertainty

def save_snapshot(model, fixed_images, fixed_masks, epoch, save_dir, device):
    """
    Saves a 4-Column visualization: MRI | Truth | AI Pred | Uncertainty
    """
    model.eval()
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    
    # TTA for Uncertainty
    with torch.no_grad():
        images = fixed_images.to(device)
        
        # 1. Standard Prediction
        pred_standard = model(images)
        
        # 2. Horizontal Flip Prediction
        img_flip = torch.flip(images, [3])
        pred_flip = torch.flip(model(img_flip), [3])
        
        # 3. Vertical Flip Prediction
        img_vflip = torch.flip(images, [2])
        pred_vflip = torch.flip(model(img_vflip), [2])
        
        # Stack and Calculate Variance (Uncertainty)
        # Shape: (3, Batch, 1, H, W)
        stack = torch.stack([pred_standard, pred_flip, pred_vflip])
        
        # Mean prediction (Robust)
        mean_pred = torch.mean(stack, dim=0)
        # Variance (Uncertainty)
        uncertainty = torch.var(stack, dim=0)
        
        # Clean up for plotting
        preds_bin = (mean_pred > 0.5).float().cpu().numpy()
        uncertainty_map = uncertainty.cpu().numpy()
        
    # Plotting first 3 samples
    # NOW 4 COLUMNS
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    plt.suptitle(f"Training Evolution - Epoch {epoch}", fontsize=16)
    
    for i in range(3):
        # 1. Original Image
        img_display = fixed_images[i].permute(1, 2, 0).cpu().numpy()
        axes[i, 0].imshow(img_display)
        if i==0: axes[i, 0].set_title("MRI Scan", fontsize=10)
        axes[i, 0].axis('off')
        
        # 2. Ground Truth
        axes[i, 1].imshow(fixed_masks[i].squeeze().cpu().numpy(), cmap='gray')
        if i==0: axes[i, 1].set_title("Ground Truth", fontsize=10)
        axes[i, 1].axis('off')
        
        # 3. AI Prediction (Cleaned)
        # Apply slight morphological opening to look cleaner in snapshots
        pred_clean = preds_bin[i].squeeze().astype(np.uint8)
        kernel = np.ones((3,3), np.uint8)
        pred_clean = cv2.morphologyEx(pred_clean, cv2.MORPH_OPEN, kernel)
        
        axes[i, 2].imshow(pred_clean, cmap='gray')
        if i==0: axes[i, 2].set_title("AI Prediction", fontsize=10)
        axes[i, 2].axis('off')
        
        # 4. Uncertainty Map
        im = axes[i, 3].imshow(uncertainty_map[i].squeeze(), cmap='inferno')
        if i==0: axes[i, 3].set_title("Uncertainty Map", fontsize=10)
        axes[i, 3].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"evolution_epoch_{epoch}.png"))
    plt.close(fig)