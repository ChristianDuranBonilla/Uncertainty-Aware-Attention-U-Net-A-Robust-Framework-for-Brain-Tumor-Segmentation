import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import os
import time
from src.config import Config
from src.dataset import get_dataloaders
from src.model import AttU_Net
from src.utils import save_metrics, calculate_metrics, save_snapshot

class ComboLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(ComboLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        bce = F.binary_cross_entropy(inputs, targets, reduction='mean')
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
        dice_loss = 1 - dice
        return 0.5 * bce + 0.5 * dice_loss

def super_train():
    cfg = Config()
    
    # Folders
    if not os.path.exists("models"): os.makedirs("models")
    if not os.path.exists(cfg.RESULTS_DIR): os.makedirs(cfg.RESULTS_DIR)
    snapshots_dir = os.path.join(cfg.RESULTS_DIR, "snapshots")
    
    print(f"[INFO] Running SUPER TRAIN on {cfg.DEVICE}")
    print("[INFO] Features: Albumentations + ComboLoss + AutoScheduler + EvolutionSnapshots")
    
    try:
        train_loader, val_loader = get_dataloaders(cfg.DATA_DIR, cfg.BATCH_SIZE)
    except Exception as e:
        print(f"[ERROR] Check dataset: {e}")
        return

    # --- SELECT FIXED BATCH FOR SNAPSHOTS ---
    # We find a batch that has tumors to make visualization useful
    fixed_images, fixed_masks = next(iter(val_loader))
    # Keep looking until we find a batch with at least some tumors
    if fixed_masks.sum() == 0:
        for imgs, msks in val_loader:
            if msks.sum() > 100:
                fixed_images, fixed_masks = imgs, msks
                break
    print(f"[INFO] Fixed validation batch selected for snapshots.")

    model = AttU_Net().to(cfg.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    criterion = ComboLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )
    
    # Extended History
    history = {
        'train_loss': [], 'val_loss': [], 
        'val_dice': [], 'val_iou': [], 
        'val_precision': [], 'val_recall': []
    }
    best_loss = float('inf')
    
    print(f"[INFO] Starting training loop for {cfg.EPOCHS} epochs...")
    start_total = time.time()

    for epoch in range(cfg.EPOCHS):
        model.train()
        train_loss = 0
        
        for i, (images, masks) in enumerate(train_loader):
            images, masks = images.to(cfg.DEVICE), masks.to(cfg.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            
            if (i + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{cfg.EPOCHS}] Step [{i+1}] Loss: {loss.item():.4f}")
            
        # Validation
        model.eval()
        val_loss = 0
        metrics_accum = {'dice': 0, 'iou': 0, 'precision': 0, 'recall': 0}
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(cfg.DEVICE), masks.to(cfg.DEVICE)
                outputs = model(images)
                
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
                # Calculate detailed metrics
                d, iou, p, r = calculate_metrics(outputs, masks)
                metrics_accum['dice'] += d
                metrics_accum['iou'] += iou
                metrics_accum['precision'] += p
                metrics_accum['recall'] += r
        
        # Averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_metrics = {k: v / len(val_loader) for k, v in metrics_accum.items()}
        
        curr_lr = optimizer.param_groups[0]['lr']
        
        print(f"--> END EPOCH {epoch+1} | LR: {curr_lr:.1e} | Val Loss: {avg_val_loss:.4f} | IoU: {avg_metrics['iou']:.4f}")
        
        # Update History
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_dice'].append(avg_metrics['dice'])
        history['val_iou'].append(avg_metrics['iou'])
        history['val_precision'].append(avg_metrics['precision'])
        history['val_recall'].append(avg_metrics['recall'])
        
        # Save snapshot
        save_snapshot(model, fixed_images, fixed_masks, epoch+1, snapshots_dir, cfg.DEVICE)
        
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), cfg.MODEL_SAVE_PATH)
            print("    [+] Model Saved (Best Score).")

    save_metrics(history, os.path.join(cfg.RESULTS_DIR, "metrics.json"))
    print(f"\n[SUCCESS] Super-Training finished in {(time.time()-start_total)/60:.1f} mins.")

if __name__ == "__main__":
    super_train()