from dataclasses import dataclass
import torch

@dataclass
class Config:
    DATA_DIR: str = "data/raw/kaggle_3m/"
    MODEL_SAVE_PATH: str = "models/att_unet_best.pth"
    RESULTS_DIR: str = "results/"
    
    IMG_SIZE: int = 256
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 1e-4
    EPOCHS: int = 25
    
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
        
    NUM_WORKERS: int = 0