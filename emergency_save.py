"""
Emergency model save during training
Run this in a separate terminal while training is running
"""
import tensorflow as tf
import os
import shutil
from datetime import datetime

print("Attempting to save current training state...")

# Check if there's a recent checkpoint
checkpoint_path = "checkpoints/best_model.keras"
if os.path.exists(checkpoint_path):
    # Get modification time
    mod_time = datetime.fromtimestamp(os.path.getmtime(checkpoint_path))
    print(f"✓ Found checkpoint last modified: {mod_time}")
    
    # Create backup with timestamp
    backup_name = f"checkpoints/backup_epoch22_{datetime.now().strftime('%Y%m%d_%H%M%S')}.keras"
    shutil.copy2(checkpoint_path, backup_name)
    print(f"✓ Backup created: {backup_name}")
    
    # Copy to final model location
    final_path = "models/vgg16_pneumonia_model.keras"
    shutil.copy2(checkpoint_path, final_path)
    print(f"✓ Copied to: {final_path}")
    
else:
    print("✗ No checkpoint found at checkpoints/best_model.keras")

print("\nNow you can safely stop training with Ctrl+C")
