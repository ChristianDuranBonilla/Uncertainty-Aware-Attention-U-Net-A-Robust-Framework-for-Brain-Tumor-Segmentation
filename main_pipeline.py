# main_pipeline.py
import subprocess
import sys
import os

def run_script(script_name):
    """ Helper to run python scripts and handle errors. """
    print(f"\n{'='*60}")
    print(f"RUNNING: {script_name}")
    print(f"{'='*60}")
    try:
        # Run script and wait for completion
        subprocess.run([sys.executable, script_name], check=True)
    except subprocess.CalledProcessError:
        print(f"\n[ERROR] {script_name} failed. Stopping pipeline.")
        sys.exit(1)

def main():
    print("--- BRAIN TUMOR SEGMENTATION PIPELINE STARTED ---")
    
    # Step 1: Download Data
    run_script("download_data.py")
    
    # Step 2: Train Model
    # (If model already exists, training will overwrite it. 
    # Logic inside train.py handles folder creation)
    run_script("train.py")
    
    # Step 3: Generate Graphs and Visuals
    run_script("visualize_results.py")
    
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()