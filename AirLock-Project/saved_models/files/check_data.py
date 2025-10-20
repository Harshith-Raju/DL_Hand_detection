import os
import numpy as np

def check_dataset():
    data_dir = "gesture_data"
    
    if not os.path.exists(data_dir):
        print("❌ gesture_data folder not found!")
        return
    
    gesture_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
    
    print("📁 Dataset Structure:")
    total_samples = 0
    for folder in sorted(gesture_folders):
        folder_path = os.path.join(data_dir, folder)
        samples = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
        print(f"  Gesture {folder}: {len(samples)} samples")
        total_samples += len(samples)
    
    print(f"\n📊 Total: {len(gesture_folders)} gestures, {total_samples} samples")
    
    if len(gesture_folders) < 2:
        print("❌ Need at least 2 gestures for training!")
        print("Run: python modules/quick_data_collection.py")
    else:
        print("✅ Dataset ready for training!")

if __name__ == "__main__":
    check_dataset()