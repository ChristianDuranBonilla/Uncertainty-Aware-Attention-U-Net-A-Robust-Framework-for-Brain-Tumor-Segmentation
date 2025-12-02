import kagglehub
import os
import shutil

# Define target path
TARGET_DIR = os.path.join(os.getcwd(), "data", "raw")

def setup_data():
    print("[INFO] Downloading dataset using kagglehub...")
    # Download latest version
    path = kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation")
    print(f"[INFO] Dataset downloaded to cache: {path}")

    # Ensure target directory exists
    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)
        print(f"[INFO] Created target directory: {TARGET_DIR}")

    # Move files
    print(f"[INFO] Moving files to {TARGET_DIR}...")
    for filename in os.listdir(path):
        src = os.path.join(path, filename)
        dst = os.path.join(TARGET_DIR, filename)
        
        # If it's a directory, we might need to merge or move
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
            
    print(f"[INFO] Data setup complete. Files are in {TARGET_DIR}")

if __name__ == "__main__":
    setup_data()