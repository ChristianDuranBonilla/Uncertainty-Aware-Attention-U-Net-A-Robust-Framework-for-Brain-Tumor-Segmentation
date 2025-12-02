import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.config import Config
from src.model import AttU_Net
from src.dataset import get_dataloaders

def predict_with_uncertainty(model, image, device, n_augmentations=10):
    """
    Performs Test-Time Augmentation (TTA) to estimate uncertainty.
    We predict multiple times on flipped versions of the image and calculate variance.
    """
    model.eval()
    predictions = []
    
    with torch.no_grad():
        # 1. Original Prediction
        pred_orig = model(image).cpu().numpy()[0, 0]
        predictions.append(pred_orig)
        
        # 2. TTA Predictions (Simulating variations)
        # Flip Horizontal
        img_flip_h = torch.flip(image, [3])
        pred_flip_h = torch.flip(model(img_flip_h), [3]).cpu().numpy()[0, 0]
        predictions.append(pred_flip_h)
        
        # Flip Vertical
        img_flip_v = torch.flip(image, [2])
        pred_flip_v = torch.flip(model(img_flip_v), [2]).cpu().numpy()[0, 0]
        predictions.append(pred_flip_v)
        
    predictions = np.array(predictions)
    
    # Mean Prediction (Robust segmentation)
    mean_prediction = np.mean(predictions, axis=0)
    
    # Variance (Uncertainty Map) - High variance = High uncertainty
    uncertainty_map = np.var(predictions, axis=0)
    
    return mean_prediction, uncertainty_map

def run_demo():
    cfg = Config()
    
    # Load Model
    print("[INFO] Loading model...")
    model = AttU_Net().to(cfg.DEVICE)
    model.load_state_dict(torch.load(cfg.MODEL_SAVE_PATH, map_location=cfg.DEVICE))
    
    # Get a sample
    _, val_loader = get_dataloaders(cfg.DATA_DIR, batch_size=1)
    # Get a sample that actually has a tumor for better visualization
    for images, masks in val_loader:
        if masks.sum() > 0: # Check if there is a tumor
            sample_img = images.to(cfg.DEVICE)
            sample_mask = masks.cpu().numpy()[0, 0]
            break
            
    print("[INFO] Running inference with uncertainty estimation...")
    prediction, uncertainty = predict_with_uncertainty(model, sample_img, cfg.DEVICE)
    
    # Plotting results for Paper
    img_display = sample_img.cpu().numpy()[0].transpose(1, 2, 0)
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.title("MRI Scan")
    plt.imshow(img_display)
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.title("Ground Truth")
    plt.imshow(sample_mask, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.title("AI Prediction")
    plt.imshow(prediction > 0.5, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.title("Uncertainty Map (Novelty)")
    plt.imshow(uncertainty, cmap='jet') # Heatmap
    plt.axis('off')
    
    output_file = "paper_result_demo.png"
    plt.savefig(output_file)
    print(f"[SUCCESS] Result saved to {output_file}")
    plt.show()

if __name__ == "__main__":
    run_demo()