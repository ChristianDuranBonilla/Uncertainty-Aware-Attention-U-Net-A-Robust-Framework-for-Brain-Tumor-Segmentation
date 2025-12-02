# Brain Tumor Segmentation with Attention U-Net

This project implements a robust deep learning pipeline for segmenting brain tumors from MRI scans using an **Attention U-Net** architecture. It features advanced training techniques, uncertainty estimation, and high-quality visualization tools suitable for research and publication.

## 🌟 Key Features

*   **Attention U-Net Architecture**: Utilizes attention gates to focus on relevant target structures (tumors) while suppressing irrelevant regions.
*   **Combo Loss Function**: Combines **Binary Cross Entropy** and **Dice Loss** to optimize for both pixel-wise accuracy and geometric overlap.
*   **Super Training Pipeline**:
    *   **Albumentations**: extensive data augmentation (elastic transforms, rotations, flips) to prevent overfitting.
    *   **AutoScheduler**: Dynamic learning rate adjustment (`ReduceLROnPlateau`) based on validation loss.
    *   **Evolution Snapshots**: Automatically saves model snapshots and visualization samples during training to track progress.
*   **Uncertainty Estimation**: Implements **Test-Time Augmentation (TTA)** to generate uncertainty maps, highlighting areas where the model is less confident.
*   **Advanced Visualization**:
    *   **Neon Overlays**: High-contrast, glowing overlays for clear segmentation boundaries.
    *   **Master Grid**: Automatically generates a comprehensive grid showing Source, Ground Truth, Prediction, and Uncertainty for multiple samples.
    *   **Side-by-Side Comparison**: Direct comparison between Ground Truth and AI predictions.

## 📂 Project Structure

```text
main/
├── data/                   # Dataset directory
│   └── raw/
│       └── kaggle_3m/      # Place Kaggle dataset here
├── models/                 # Saved models and checkpoints
├── results/                # Training metrics, snapshots, and final visualizations
├── src/                    # Source code
│   ├── config.py           # Configuration parameters (paths, hyperparameters)
│   ├── dataset.py          # Custom Dataset and DataLoader with Albumentations
│   ├── model.py            # Attention U-Net implementation
│   └── utils.py            # Helper functions for metrics and logging
├── main_pipeline.py        # One-click script to run the entire pipeline
├── train.py                # Training script
├── inference.py            # Single-sample inference demo
├── visualize_results.py    # Batch visualization and Master Grid generation
├── download_data.py        # Script to download/verify data
└── requirements.txt        # Python dependencies
```

## 🛠️ Installation

### Prerequisites
*   Python 3.8 or higher
*   CUDA-capable GPU (recommended) or MPS (Mac) / CPU

### Setup

1.  **Clone the repository** (if applicable) or navigate to the project folder.

2.  **Create a Virtual Environment**:
    ```bash
    # Windows
    python -m venv .venv
    .venv\Scripts\activate

    # macOS / Linux
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 📊 Data Preparation

1.  Download the **LGG Segmentation Dataset** from Kaggle:
    [https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
2.  Extract the contents into `data/raw/kaggle_3m/`.
3.  Ensure the structure looks like this:
    ```text
    data/raw/kaggle_3m/
    ├── TCGA_CS_4941_19960909/
    ├── TCGA_CS_4942_19970222/
    ...
    └── data.csv
    ```

## 🚀 Usage

### 1. Full Pipeline (Recommended)
To run the entire workflow (Download check -> Train -> Visualize), simply execute:
```bash
python main_pipeline.py
```

### 2. Training Only
To train the model from scratch:
```bash
python train.py
```
*   **Config**: Adjust hyperparameters (Batch Size, LR, Epochs) in `src/config.py`.
*   **Output**: Best model saved to `models/att_unet_best.pth`. Metrics saved to `results/metrics.json`.

### 3. Inference Demo
To run a single-sample inference with uncertainty estimation:
```bash
python inference.py
```
This will display a window with the MRI, Ground Truth, Prediction, and Uncertainty Map.

### 4. Visualization & Master Grid
To generate high-quality visualizations for multiple samples:
```bash
python visualize_results.py
```
*   Generates `MASTER_GRID_3Rows_4Cols.png` in `results/`.
*   Saves individual "Neon" style images for use in papers/reports.

## 📈 Results

After running the pipeline, check the `results/` directory for:
*   **`metrics.json`**: Training history (Loss, IoU, Dice, Precision, Recall).
*   **`snapshots/`**: Epoch-by-epoch visualizations to see how the model improved.
*   **`MASTER_GRID_*.png`**: The final high-resolution comparison grid.

---
*Created for Computer Vision Research & Reproduction.*

# Uncertainty-Aware-Attention-U-Net-A-Robust-Framework-for-Brain-Tumor-Segmentation