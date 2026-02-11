import numpy as np
import tensorflow as tf
import cv2, os
from tensorflow.keras.preprocessing import image

def gradcam_heatmap(model, img_path, output_path='results/xai_outputs/gradcam.png', layer_name='block5_conv4'):
    """
    Generates Grad-CAM heatmap and overlay for VGG19 Sequential models.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load image
    img = image.load_img(img_path, target_size=(224, 224), color_mode='rgb')
    img_array = image.img_to_array(img)[np.newaxis, ...] / 255.0
    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)

    # Get base_model if model is Sequential
    if hasattr(model.layers[0], "layers"):
        base_model = model.layers[0]
    else:
        base_model = model

    # Check if specified layer exists
    if layer_name not in [layer.name for layer in base_model.layers]:
        print(f"Layer '{layer_name}' not found. Using last conv layer.")
        # Find last conv layer
        for layer in reversed(base_model.layers):
            if 'conv' in layer.name:
                layer_name = layer.name
                print(f"Using layer: {layer_name}")
                break

    last_conv_layer = base_model.get_layer(layer_name)
    
    # For Sequential models, we need to manually extract intermediate outputs
    # Create a new model from base_model input to the conv layer
    conv_layer_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=last_conv_layer.output
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        # Get conv outputs (from base model)
        conv_outputs = conv_layer_model(img_array)
        # Watch these outputs so we can compute gradients wrt them
        tape.watch(conv_outputs)
        
        # Now we need to pass through the rest of the model
        # Get all layers after the conv layer in the full model
        x = conv_outputs
        
        # For Sequential models: process through remaining layers
        if hasattr(model.layers[0], "layers"):
            # Skip to after the VGG19 base in the Sequential model
            for layer in model.layers[1:]:  # Skip the VGG19 base layer
                x = layer(x)
        else:
            # Process through layers after conv_layer in base_model
            found_conv = False
            for layer in base_model.layers:
                if found_conv:
                    x = layer(x)
                if layer.name == layer_name:
                    found_conv = True
            # Then through any additional layers in the full model
            if model != base_model:
                for i, layer in enumerate(model.layers):
                    if i > 0:  # Skip base_model layer
                        x = layer(x)
        
        predictions = x
        # Focus on PNEUMONIA class (index 1) specifically
        pneumonia_score = predictions[:, 1]

    # Gradient of the pneumonia class score with respect to conv outputs
    grads = tape.gradient(pneumonia_score, conv_outputs)
    
    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the conv outputs by the gradients
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    
    # ReLU and normalize
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)

    # Convert to NumPy array
    heatmap = heatmap.numpy()

    # Apply more aggressive threshold for clearest regions (top 20%)
    threshold = np.percentile(heatmap, 80)
    heatmap_thresholded = np.where(heatmap >= threshold, heatmap, 0)
    
    # Renormalize after thresholding
    if np.max(heatmap_thresholded) > 0:
        heatmap_thresholded = heatmap_thresholded / np.max(heatmap_thresholded)

    # Resize and create high-quality overlay
    img_cv = cv2.imread(img_path)
    img_cv = cv2.resize(img_cv, (224, 224))
    heatmap_resized = cv2.resize(heatmap_thresholded, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Create overlay with stronger heatmap visibility
    mask = (heatmap_resized > 0.15).astype(np.float32)[:, :, np.newaxis]
    overlay = (img_cv * (1 - mask * 0.5) + heatmap_color * mask * 0.5).astype(np.uint8)

    cv2.imwrite(output_path, overlay)
    print(f"  Grad-CAM saved to {output_path}")
    return output_path
