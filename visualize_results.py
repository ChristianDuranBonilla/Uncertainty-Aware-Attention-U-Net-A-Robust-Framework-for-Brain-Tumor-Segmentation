import torch
import matplotlib.pyplot as plt
import os
import cv2
import numpy as np
from src.config import Config
from src.model import AttU_Net
from src.dataset import get_dataloaders

# Set plotting style
plt.style.use('dark_background')

def create_neon_overlay(image_gray, heatmap_data, colormap, threshold=0.1, dilate=False, rgb_convert=True):
    """Creates a neon-style overlay of a heatmap on a grayscale image."""
    heatmap_data[heatmap_data < threshold] = 0
    heatmap_uint8 = (heatmap_data * 255).astype(np.uint8)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    
    # Mask background
    mask_zeros = heatmap_data == 0
    colored_heatmap[mask_zeros] = 0 
    
    if dilate:
        kernel = np.ones((3,3), np.uint8)
        colored_heatmap = cv2.dilate(colored_heatmap, kernel, iterations=1)
    
    img_bgr = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2BGR)
    final_image_bgr = cv2.addWeighted(img_bgr, 0.8, colored_heatmap, 0.9, 0)
    
    if rgb_convert:
        return cv2.cvtColor(final_image_bgr, cv2.COLOR_BGR2RGB)
    return final_image_bgr

def create_combined_overlay(img_gray, mean_prob, uncertainty, pred_thresh=0.6, unc_thresh=0.05):
    """Combines prediction (Gold) and uncertainty (Turbo) on the original image."""
    base_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    
    # Prediction Layer (Gold)
    pred_mask = (mean_prob > pred_thresh).astype(np.uint8)
    pred_layer = np.zeros_like(base_rgb)
    pred_layer[pred_mask == 1] = (255, 215, 0) 

    # Uncertainty Layer (Turbo)
    unc_data = uncertainty.copy()
    unc_data[unc_data < unc_thresh] = 0
    unc_uint8 = (unc_data * 255).astype(np.uint8)
    unc_colormap_bgr = cv2.applyColorMap(unc_uint8, cv2.COLORMAP_TURBO)
    unc_rgb = cv2.cvtColor(unc_colormap_bgr, cv2.COLOR_BGR2RGB)
    unc_rgb[unc_data == 0] = 0
    
    # Dilate uncertainty for visibility
    kernel = np.ones((3,3), np.uint8)
    unc_rgb_dilated = cv2.dilate(unc_rgb, kernel, iterations=1)

    # Blend
    intermediate = cv2.addWeighted(base_rgb, 1.0, pred_layer, 0.4, 0)
    final_combined = cv2.add(intermediate, unc_rgb_dilated)
    return final_combined

# MAIN VISUALIZATION FUNCTION

def visualize_ultimate(model, loader, device, save_dir, num_samples=3):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    found = 0
    samples = []
    
    # Search for images with significant tumor area (>300 pixels)
    print("[INFO] Searching for significant samples...")
    for images, masks in loader:
        if found >= num_samples: break
        for i in range(len(images)):
            if found >= num_samples: break
            if masks[i].sum() > 300: 
                samples.append((images[i], masks[i]))
                found += 1
    
    if not samples: 
        print("[WARNING] No suitable samples found.")
        return

    print(f"[INFO] Saving images to: {save_dir} ...")
    
    # List to accumulate row data for the Master Grid
    grid_collection = [] 

    for idx, (img_tensor, mask_tensor) in enumerate(samples):
        sample_id = idx + 1
        print(f"Processing Sample {sample_id}/{num_samples}...")

        img_input = img_tensor.unsqueeze(0).to(device)
        
        # INFERENCE (TTA)
        with torch.no_grad():
            # Test-Time Augmentation: Standard, H-Flip, V-Flip
            p_std = model(img_input).sigmoid()
            p_h = torch.flip(model(torch.flip(img_input, [3])).sigmoid(), [3])
            p_v = torch.flip(model(torch.flip(img_input, [2])).sigmoid(), [2])
            
            stack = torch.stack([p_std, p_h, p_v])
            mean_prob = torch.mean(stack, dim=0).cpu().numpy()[0, 0]
            uncertainty = torch.var(stack, dim=0).cpu().numpy()[0, 0]
            
            # Normalize uncertainty for visualization
            uncertainty = uncertainty / (uncertainty.max() + 1e-5)
            uncertainty = np.power(uncertainty, 0.7) 

        # IMAGE PREPARATION
        img_gray = (img_tensor[0].cpu().numpy() * 255).astype(np.uint8)
        gt_mask = mask_tensor.squeeze().numpy().astype(np.uint8)
        
        # 1. Ground Truth (Green Contours)
        img_gt = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_gt, contours, -1, (0, 255, 0), 2)
        
        # 2. AI Prediction (Heatmap)
        img_ai = create_neon_overlay(img_gray, mean_prob, cv2.COLORMAP_HOT, threshold=0.6, dilate=False)
        
        # 3. Uncertainty Map (Turbo)
        img_unc = create_neon_overlay(img_gray, uncertainty, cv2.COLORMAP_TURBO, threshold=0.05, dilate=True)

        # 4. Combined Overlay
        img_combined = create_combined_overlay(img_gray, mean_prob, uncertainty, pred_thresh=0.6, unc_thresh=0.05)

        # Collect for Master Grid: [Source, GT, AI, Uncertainty]
        grid_collection.append([img_gray, img_gt, img_ai, img_unc])

        # TASK A: SAVE INDIVIDUAL IMAGES
        individuals = [
            (img_gray, "01_source", 'gray'),
            (img_gt,   "02_gt", None),
            (img_ai,   "03_ai_pred", None),
            (img_unc,  "04_uncertainty", None)
        ]

        for img_data, suffix, cmap in individuals:
            plt.figure(figsize=(8, 8))
            plt.imshow(img_data, cmap=cmap)
            plt.axis('off')
            filename = f"sample_{sample_id:02d}_Single_{suffix}.png"
            plt.savefig(os.path.join(save_dir, filename), dpi=300, facecolor='black', bbox_inches='tight', pad_inches=0)
            plt.close()

        # TASK B: 2-COLUMN COMPARISON (GT vs Combined)
        fig_comp, axes_comp = plt.subplots(1, 2, figsize=(12, 6))
        
        # Col 1: GT
        axes_comp[0].imshow(img_gt)
        axes_comp[0].set_title("Ground Truth", fontsize=18, color='white', fontweight='bold')
        axes_comp[0].axis('off')
        
        # Col 2: Combined
        axes_comp[1].imshow(img_combined)
        axes_comp[1].set_title("AI Combined (Pred+Unc)", fontsize=18, color='white', fontweight='bold')
        axes_comp[1].axis('off')
        
        comp_filename = f"sample_{sample_id:02d}_Comparison_2Col.png"
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, comp_filename), dpi=300, facecolor='black', bbox_inches='tight')
        plt.close(fig_comp)

    # TASK C: MASTER GRID (Rows x 4 Cols)
    if len(grid_collection) > 0:
        print("[INFO] Generating Master Grid...")
        
        nrows = len(grid_collection)
        ncols = 4
        
        # Adjust figure size dynamically based on rows
        fig_grid, axes_grid = plt.subplots(nrows, ncols, figsize=(24, 6 * nrows))
        
        column_titles = ["Source MRI", "Ground Truth", "AI Prediction", "Uncertainty"]
        colormaps = ['gray', None, None, None]

        # Ensure axes_grid is iterable as 2D array even if rows=1
        if nrows == 1:
            axes_grid = np.array([axes_grid])

        for r in range(nrows):
            images_row = grid_collection[r]
            
            for c in range(ncols):
                ax = axes_grid[r, c]
                ax.imshow(images_row[c], cmap=colormaps[c])
                ax.axis('off')
                
                # Title only on top row
                if r == 0:
                    ax.set_title(column_titles[c], fontsize=22, color='white', fontweight='bold', pad=20)
        
        plt.tight_layout()
        master_filename = "MASTER_GRID_3Rows_4Cols.png"
        plt.savefig(os.path.join(save_dir, master_filename), dpi=300, facecolor='black', bbox_inches='tight')
        plt.close(fig_grid)
        print(f"[INFO] Master Grid saved as {master_filename}")

    print(f"[INFO] All requested images saved to {save_dir}")

def main():
    cfg = Config()
    print("[INFO] Loading model...")
    model = AttU_Net().to(cfg.DEVICE)
    
    if os.path.exists(cfg.MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(cfg.MODEL_SAVE_PATH, map_location=cfg.DEVICE))
        _, val_loader = get_dataloaders(cfg.DATA_DIR, batch_size=16)
        
        # Ensure num_samples >= 3 for a better grid
        visualize_ultimate(model, val_loader, cfg.DEVICE, cfg.RESULTS_DIR, num_samples=3)
    else:
        print("[ERROR] No model found.")

if __name__ == "__main__":
    main()