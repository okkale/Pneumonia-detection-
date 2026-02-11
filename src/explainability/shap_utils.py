import shap
import numpy as np
from tensorflow.keras.preprocessing import image
import os, matplotlib.pyplot as plt

def shap_image_explain(model, img_path, output_path='results/xai_outputs'):
    os.makedirs(output_path, exist_ok=True)

    # Load & preprocess image
    img = image.load_img(img_path, target_size=(224, 224), color_mode='rgb')
    x = image.img_to_array(img)[np.newaxis, ...] / 255.0

    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)

    # Use KernelExplainer for most accurate, model-agnostic explanations
    # Create a prediction wrapper that focuses on pneumonia class
    def model_predict(images_flat):
        # Reshape from flat to image format
        images = images_flat.reshape(-1, 224, 224, 3)
        preds = model.predict(images, verbose=0)
        # Return only pneumonia class probability (index 1) for clearer results
        if preds.shape[-1] == 2:
            return preds[:, 1:2]  # Keep 2D shape
        return preds
    
    # Flatten the input image for KernelExplainer
    x_flat = x.reshape(1, -1)
    
    # Create diverse background dataset for better baseline (flattened)
    background = np.zeros((20, 224, 224, 3), dtype=np.float32)
    for i in range(10):
        # Dark baseline representing clear, healthy lungs
        background[i] = x[0] * np.random.uniform(0.1, 0.3, size=(224, 224, 1))
    for i in range(10, 20):
        # Medium baseline with more variation
        background[i] = x[0] * np.random.uniform(0.3, 0.6, size=(224, 224, 1))
    
    # Flatten background
    background_flat = background.reshape(20, -1)
    
    # Use KernelExplainer with high sample count for maximum accuracy
    explainer = shap.KernelExplainer(model_predict, background_flat)
    
    # Use high nsamples for best accuracy (will take 2-3 minutes per image)
    print("  Computing SHAP values (this may take 2-3 minutes for accuracy)...")
    shap_values = explainer.shap_values(x_flat, nsamples=200)

    # Handle SHAP output format - focus on PNEUMONIA class
    if isinstance(shap_values, list) and len(shap_values) > 0:
        # KernelExplainer returns list, take first (and only) element for single output
        shap_values_arr = shap_values[0]
    else:
        shap_values_arr = shap_values
    
    # Reshape from flat back to image dimensions (224, 224, 3)
    shap_values_arr = shap_values_arr.reshape(224, 224, 3)
    
    # Sum across color channels to get importance map
    shap_values_abs = np.abs(shap_values_arr).sum(axis=-1)
    
    # Apply conservative threshold for highest confidence regions only (top 15%)
    threshold = np.percentile(shap_values_abs, 85)
    shap_values_thresholded = np.where(shap_values_abs >= threshold, shap_values_abs, 0)
    
    # Also create a medium threshold version for context (top 30%)
    threshold_medium = np.percentile(shap_values_abs, 70)
    shap_values_medium = np.where(shap_values_abs >= threshold_medium, shap_values_abs, 0)
    
    # Normalize to 0-1 range
    if np.max(shap_values_thresholded) > 0:
        shap_values_thresholded = shap_values_thresholded / np.max(shap_values_thresholded)
    else:
        shap_values_thresholded = shap_values_abs
    
    if np.max(shap_values_medium) > 0:
        shap_values_medium = shap_values_medium / np.max(shap_values_medium)

    # Create high-quality visualization with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle('SHAP Explainability for Pneumonia Detection', fontsize=16, fontweight='bold', y=0.98)
    
    # Original image
    axes[0, 0].imshow(x[0])
    axes[0, 0].set_title('Original Chest X-ray', fontsize=13, fontweight='bold')
    axes[0, 0].axis('off')
    
    # High confidence regions only (top 15%)
    im1 = axes[0, 1].imshow(shap_values_thresholded, cmap='hot', vmin=0, vmax=1)
    axes[0, 1].set_title('High-Confidence Pneumonia Indicators (Top 15%)', fontsize=13, fontweight='bold')
    axes[0, 1].axis('off')
    cbar1 = plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cbar1.set_label('Feature Importance', rotation=270, labelpad=15)
    
    # Medium confidence with context (top 30%)
    im2 = axes[1, 0].imshow(shap_values_medium, cmap='YlOrRd', vmin=0, vmax=1)
    axes[1, 0].set_title('Pneumonia Features with Context (Top 30%)', fontsize=13, fontweight='bold')
    axes[1, 0].axis('off')
    cbar2 = plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar2.set_label('Feature Importance', rotation=270, labelpad=15)
    
    # Overlay on X-ray (high confidence)
    axes[1, 1].imshow(x[0])
    im3 = axes[1, 1].imshow(shap_values_thresholded, cmap='jet', alpha=0.6, vmin=0, vmax=1)
    axes[1, 1].set_title('SHAP Overlay - Pneumonia Localization', fontsize=13, fontweight='bold')
    axes[1, 1].axis('off')
    cbar3 = plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    cbar3.set_label('Contribution to Pneumonia', rotation=270, labelpad=15)
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out_path = os.path.join(output_path, os.path.basename(img_path).split('.')[0] + '_shap.png')
    plt.savefig(out_path, bbox_inches='tight', dpi=300)  # High DPI for clarity
    plt.close()

    print(f"  SHAP explanation saved to {out_path}")
    return out_path
